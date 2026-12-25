"""Map independent perturbations over indices without allocating a full identity matrix."""

from functools import partial

from ml_scratch.numpy.backpropagation.gradient_check import GradientCheckResult, check_gradient

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64
from ml_scratch.numpy.validation import positive

__all__ = [
    "GradientCheckResult",
    "check_gradient",
    "check_network_gradient",
    "numerical_gradient",
    "forward_difference_gradient",
]


@partial(jax.jit, static_argnums=(0, 5))
def _differences(loss, p, x, y, eps, central):
    base = loss(p, x, y)

    def estimate(i):
        above = loss(p.at[i].add(eps), x, y)
        if central:
            return (above - loss(p.at[i].add(-eps), x, y)) / (2 * eps)
        return (above - base) / eps

    return jax.lax.map(estimate, jnp.arange(len(p)), batch_size=16)


@enable_x64()
def numerical_gradient(network, dataset, epsilon=1e-5):
    positive(epsilon, "epsilon")
    return _differences(
        network._loss, network.parameters(), *network._validate(dataset), epsilon, True
    )


@enable_x64()
def forward_difference_gradient(network, dataset, epsilon=1e-5):
    positive(epsilon, "epsilon")
    return _differences(
        network._loss, network.parameters(), *network._validate(dataset), epsilon, False
    )


def check_network_gradient(network, dataset, epsilon=1e-5, tolerance=1e-7):
    return check_gradient(
        network.gradient(dataset), numerical_gradient(network, dataset, epsilon), tolerance
    )
