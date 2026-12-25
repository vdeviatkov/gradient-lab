"""Vectorized least squares with explicit elimination and batch/SGD/mini-batch descent."""

import numpy as np
from ml_scratch.numpy.linear_regression.config import (
    Optimizer,
    TrainingConfig,
    TrainingResult,
)
from ml_scratch.numpy.linear_regression.model import (
    _design,
    solve_linear_system,
)
from ml_scratch.numpy.linear_regression.model import (
    standardize as standardize,
)

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64, training
from ml_scratch.numpy.validation import dataset, matrix, positive, positive_integer, vector


@enable_x64()
def hessian(data):
    x = jnp.asarray(_design(data)[0])
    return 2 / len(x) * (x.T @ x)


@jax.jit
def _power(a, iterations, tolerance):
    def step(state):
        i, v, old, _ = state
        product = a @ v
        norm = jnp.linalg.norm(product)
        done = (norm == 0) | (jnp.abs(norm - old) <= tolerance * jnp.maximum(norm, 1.0))
        return i + 1, product / jnp.where(norm == 0, 1.0, norm), norm, done

    return jax.lax.while_loop(
        lambda st: (st[0] < iterations) & ~st[3], step, (0, jnp.ones(len(a)), 0.0, False)
    )[2]


@enable_x64()
def largest_hessian_eigenvalue(data, *, iterations=10000, tolerance=1e-15):
    positive_integer(iterations, "iterations")
    positive(tolerance, "tolerance")
    return float(_power(hessian(data), iterations, tolerance))


@enable_x64()
def hessian_eigenvalue_range(data, *, iterations=10000, tolerance=1e-15):
    a = hessian(data)
    positive_integer(iterations, "iterations")
    positive(tolerance, "tolerance")
    largest = float(_power(a, iterations, tolerance))
    gap = float(_power(largest * jnp.eye(len(a)) - a, iterations, tolerance))
    return max(0.0, largest - gap), largest


def condition_number(data):
    smallest, largest = hessian_eigenvalue_range(data)
    return largest / smallest if smallest else float("inf")


def _loss(params, x, y):
    w, b = params
    return jnp.mean((x @ w + b - y) ** 2)


def _gradient(params, x, y):
    w, b = params
    residual = x @ w + b - y
    return 2 / len(x) * (x.T @ residual), 2 * residual.mean()


class LinearRegression:
    @enable_x64()
    def __init__(self, feature_count):
        positive_integer(feature_count, "feature_count")
        self.feature_count = feature_count
        self.weights, self.bias = jnp.zeros(feature_count), 0.0

    @enable_x64()
    def predict(self, features):
        return float(vector(features, self.feature_count) @ self.weights + self.bias)

    @enable_x64()
    def predict_many(self, examples):
        return matrix(list(examples), self.feature_count) @ self.weights + self.bias

    @enable_x64()
    def mean_squared_error(self, data):
        x, y = dataset(data, self.feature_count)
        return float(_loss((self.weights, self.bias), x, y))

    @enable_x64()
    def r_squared(self, data):
        x, y = dataset(data, self.feature_count)
        total = float(np.sum((y - y.mean()) ** 2))
        if total == 0:
            raise ValueError("r_squared is undefined when every target is identical")
        return 1 - float(np.sum((x @ self.weights + self.bias - y) ** 2)) / total

    @enable_x64()
    def gradient(self, data):
        return _gradient((self.weights, self.bias), *dataset(data, self.feature_count))

    @enable_x64()
    def autodiff_gradient(self, data):
        return jax.grad(_loss)((self.weights, self.bias), *dataset(data, self.feature_count))

    @enable_x64()
    def fit_closed_form(self, data):
        x, y = dataset(data, self.feature_count)
        design = jnp.column_stack((jnp.ones(len(x)), x))
        theta = solve_linear_system(design.T @ design, design.T @ y)
        self.bias, self.weights = float(theta[0]), jnp.asarray(theta[1:])

    @enable_x64()
    def fit(self, data, config=None):
        config = config or TrainingConfig()
        x, y = dataset(data, self.feature_count)
        positive(config.learning_rate, "learning_rate")
        positive_integer(config.max_epochs, "max_epochs")
        positive_integer(config.batch_size, "batch_size")
        if not isinstance(config.optimizer, Optimizer):
            raise ValueError("unknown optimizer")
        if not np.isfinite(config.target_mse) or config.target_mse < 0:
            raise ValueError("target_mse must be finite and non-negative")
        size = (
            len(x)
            if config.optimizer is Optimizer.BATCH
            else 1
            if config.optimizer is Optimizer.STOCHASTIC
            else min(config.batch_size, len(x))
        )
        params = self.weights, self.bias
        if size == len(x):
            count, params, losses, _ = training.full_batch(
                params,
                x,
                y,
                config.learning_rate,
                config.target_mse,
                config.max_epochs,
                _gradient,
                _loss,
            )
            history = losses[: int(count)].tolist()
        else:
            x, y = jnp.asarray(x), jnp.asarray(y)
            history = []
            for order in training.permutations(len(x), size, config):
                params = training.epoch(params, x, y, order, config.learning_rate, _gradient, size)
                loss = float(_loss(params, x, y))
                history.append(loss)
                if not np.isfinite(loss) or loss <= config.target_mse:
                    break
        self.weights, self.bias = params[0], float(params[1])
        diverged = not np.isfinite(history[-1])
        return TrainingResult(
            len(history), history[-1] <= config.target_mse, tuple(history), diverged
        )
