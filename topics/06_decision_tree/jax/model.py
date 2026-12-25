"""JIT split scoring and routing with a host-managed tree of variable size."""

from functools import partial

import numpy as np
from ml_scratch.numpy.decision_tree.config import DecisionTreeConfig as DecisionTreeConfig
from ml_scratch.numpy.decision_tree.model import DecisionTreeClassifier as HostTree
from ml_scratch.numpy.decision_tree.model import _checked_counts, _midpoint

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64


def _impurity(counts, entropy):
    # Padded rows can produce an empty child, which the split mask excludes.
    p = counts / jnp.maximum(counts.sum(-1, keepdims=True), 1)
    if entropy:
        return -(p * jnp.log2(jnp.where(p > 0, p, 1.0))).sum(-1)
    return jnp.maximum(0.0, 1.0 - (p * p).sum(-1))


@enable_x64()
def gini_impurity(counts):
    return _impurity(jnp.asarray(_checked_counts(counts)), False)


@enable_x64()
def entropy_impurity(counts):
    return _impurity(jnp.asarray(_checked_counts(counts)), True)


@partial(jax.jit, static_argnames=("entropy",))
def _sweep(x, labels, n, minimum, entropy):
    order = jnp.argsort(x, axis=0, stable=True)
    values = jnp.take_along_axis(x, order, axis=0)
    left = jnp.cumsum(labels[order], axis=0)[:-1]
    total = labels.sum(0)
    sizes = jnp.arange(1, len(x))[:, None]
    # Compare weighted child costs. Feature-major order breaks ties by feature,
    # then by threshold. Dividing only after the sum avoids asymmetric rounding.
    cost = sizes * _impurity(left, entropy) + (n - sizes) * _impurity(total - left, entropy)
    valid = (values[:-1] < values[1:]) & (sizes >= minimum) & (n - sizes >= minimum)
    costs = jnp.where(valid, cost, jnp.inf).T
    f, i = jnp.unravel_index(jnp.argmin(costs), costs.shape)
    return _impurity(total, entropy) - costs[f, i] / n, f, values[i, f], values[i + 1, f]


@partial(jax.jit, static_argnames=("record",))
def _route_rows(x, feature, threshold, left, right, record):
    rows = jnp.arange(len(x))
    nodes = jnp.zeros(len(x), dtype=left.dtype)
    path = jnp.zeros((len(x), len(left)), dtype=bool) if record else None

    def advance(state):
        node, path = state
        child = jnp.where(x[rows, feature[node]] <= threshold[node], left[node], right[node])
        node = jnp.where(left[node] < 0, node, child)
        return node, path.at[rows, node].set(True) if record else None

    if record:
        path = path.at[:, 0].set(True)
    return jax.lax.while_loop(lambda st: (left[st[0]] >= 0).any(), advance, (nodes, path))


class DecisionTreeClassifier(HostTree):
    """Reuse preorder storage, stopping rules and reduced-error pruning across backends."""

    @staticmethod
    @enable_x64()
    def _split(x, one_hot, indices, counts, parent_impurity, impurity, config):
        # Bucket by powers of two so different nodes reuse the same compiled shapes.
        n = len(indices)
        padding = (0, (1 << (n - 1).bit_length()) - n)
        values = np.pad(x[indices], (padding, (0, 0)), constant_values=np.inf)
        labels = np.pad(one_hot[indices], (padding, (0, 0)))
        gain, feature, lo, hi = _sweep(
            values, labels, n, config.min_samples_leaf, config.criterion == "entropy"
        )
        if not np.isfinite(gain):
            return None
        return float(gain), int(feature), _midpoint(float(lo), float(hi))

    @enable_x64()
    def _route(self, x, record_path=False):
        nodes, path = _route_rows(
            x, self.feature, self.threshold, self.left, self.right, record_path
        )
        return np.asarray(nodes), np.asarray(path) if record_path else None
