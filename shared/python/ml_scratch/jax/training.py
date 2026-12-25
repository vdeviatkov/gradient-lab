"""One compiled epoch of explicit mini-batch SGD with host-controlled permutations."""

import random
from functools import partial

import jax
import jax.numpy as jnp


def permutations(n, size, config):
    order = list(range(n))
    rng = random.Random(config.seed)
    for _ in range(config.max_epochs):
        if config.shuffle and size < n:
            rng.shuffle(order)
        yield jnp.asarray(order)


def features(x):
    # Gather before promoting raw MNIST bytes to avoid a full float64 image copy.
    return x.astype(jnp.float64) / 255.0 if x.dtype == jnp.uint8 else x


@partial(jax.jit, static_argnames=("gradient", "size"))
def epoch(params, x, y, order, rate, gradient, size, *args):
    def step(state, rows):
        grads = gradient(state, features(x[rows]), y[rows], *args)
        return jax.tree.map(lambda p, g: p - rate * g, state, grads), None

    # The tail has its own static shape and is averaged by its actual length.
    stop = len(order) // size * size
    params, _ = jax.lax.scan(step, params, order[:stop].reshape(-1, size))
    if stop < len(order):
        params, _ = step(params, order[stop:])
    return params


@partial(jax.jit, static_argnames=("gradient", "objective", "limit"))
def full_batch(params, x, y, rate, target, limit, gradient, objective):
    """Stop on the first qualifying post-update loss, retaining the actual history."""

    def active(state):
        i, _, _, running = state
        return (i < limit) & running

    def step(state):
        i, p, history, _ = state
        g = gradient(p, x, y)
        p = jax.tree.map(lambda value, slope: value - rate * slope, p, g)
        loss = objective(p, x, y)
        return i + 1, p, history.at[i].set(loss), jnp.isfinite(loss) & (loss > target)

    return jax.lax.while_loop(active, step, (0, params, jnp.zeros(limit), True))
