"""Batch matrix backpropagation for a tanh hidden layer and binary logit."""

import math
import random

import numpy as np
from ml_scratch.numpy.mlp.config import MlpParameters, MlpTrainingResult

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64, training
from ml_scratch.numpy.validation import (
    dataset,
    matrix,
    positive,
    positive_integer,
    vector,
)


def _forward(params, x):
    w, b, v, c = params
    h = jnp.tanh(x @ w.T + b)
    return h, h @ v + c


def _loss(params, x, y):
    z = _forward(params, x)[1]
    return jnp.logaddexp(0.0, jnp.where(y == 1, -z, z)).mean()


def _gradient(params, x, y):
    h, z = _forward(params, x)
    delta = (jax.nn.sigmoid(z) - y) / len(x)
    hidden = delta[:, None] * params[2] * (1 - h * h)
    return hidden.T @ x, hidden.sum(0), h.T @ delta, delta.sum()


class XorMlp:
    @enable_x64()
    def __init__(self, hidden_units=4, learning_rate=0.5, seed=0, feature_count=2):
        positive_integer(hidden_units, "hidden_units")
        positive_integer(feature_count, "feature_count")
        positive(learning_rate, "learning_rate")
        self.hidden_units, self.feature_count = hidden_units, feature_count
        self.learning_rate, self.seed = learning_rate, seed
        rng = random.Random(seed)
        limit = math.sqrt(6 / (feature_count + hidden_units))
        self.input_weights = jnp.array(
            [
                [rng.uniform(-limit, limit) for _ in range(feature_count)]
                for _ in range(hidden_units)
            ]
        )
        self.hidden_biases = jnp.zeros(hidden_units)
        limit = math.sqrt(6 / (hidden_units + 1))
        self.output_weights = jnp.array([rng.uniform(-limit, limit) for _ in range(hidden_units)])
        self.output_bias = 0.0

    def _params(self):
        return self.input_weights, self.hidden_biases, self.output_weights, self.output_bias

    @enable_x64()
    def hidden_activations(self, features):
        return _forward(self._params(), vector(features, self.feature_count))[0]

    @enable_x64()
    def logit(self, features):
        return float(_forward(self._params(), vector(features, self.feature_count))[1])

    @enable_x64()
    def predict_probability(self, features):
        return float(jax.nn.sigmoid(self.logit(features)))

    @enable_x64()
    def predict(self, features):
        return int(self.logit(features) >= 0)

    @enable_x64()
    def predict_many(self, examples):
        x = matrix(list(examples), self.feature_count)
        return (_forward(self._params(), x)[1] >= 0).astype(int)

    @enable_x64()
    def binary_cross_entropy(self, data):
        return float(_loss(self._params(), *dataset(data, self.feature_count, binary=True)))

    @enable_x64()
    def accuracy(self, data):
        x, y = dataset(data, self.feature_count, binary=True)
        return float(jnp.mean(self.predict_many(x) == y, dtype=jnp.float64))

    @enable_x64()
    def gradient(self, data):
        return MlpParameters(
            *_gradient(self._params(), *dataset(data, self.feature_count, binary=True))
        )

    @enable_x64()
    def autodiff_gradient(self, data):
        x, y = dataset(data, self.feature_count, binary=True)
        return MlpParameters(*jax.grad(_loss)(self._params(), x, y))

    @enable_x64()
    def numerical_gradient(self, data, epsilon=1e-5):
        from jax.flatten_util import ravel_pytree

        positive(epsilon, "epsilon")
        x, y = dataset(data, self.feature_count, binary=True)
        flat, unpack = ravel_pytree(self._params())

        def estimate(i):
            above = _loss(unpack(flat.at[i].add(epsilon)), x, y)
            below = _loss(unpack(flat.at[i].add(-epsilon)), x, y)
            return (above - below) / (2 * epsilon)

        return MlpParameters(*unpack(jax.vmap(estimate)(jnp.arange(len(flat)))))

    @enable_x64()
    def fit(self, data, *, max_epochs=10000, target_loss=0.02):
        x, y = dataset(data, self.feature_count, binary=True)
        positive_integer(max_epochs, "max_epochs")
        positive(target_loss, "target_loss")
        count, params, losses, _ = training.full_batch(
            self._params(), x, y, self.learning_rate, target_loss, max_epochs, _gradient, _loss
        )
        self.input_weights, self.hidden_biases, self.output_weights, self.output_bias = params
        history = tuple(losses[: int(count)].tolist())
        if not math.isfinite(history[-1]):
            raise RuntimeError("training diverged to a non-finite loss")
        return MlpTrainingResult(len(history), history[-1] <= target_loss, history)

    @property
    @enable_x64()
    def parameters(self):
        # Copy into immutable tuples so later updates cannot change this snapshot.
        return MlpParameters(
            tuple(map(tuple, self.input_weights.tolist())),
            tuple(self.hidden_biases.tolist()),
            tuple(self.output_weights.tolist()),
            float(self.output_bias),
        )

    @enable_x64()
    def set_parameters(self, parameters):
        w = matrix(parameters.input_weights, self.feature_count)
        if len(w) != self.hidden_units:
            raise ValueError("input_weights must have one row per hidden unit")
        b = vector(parameters.hidden_biases, self.hidden_units)
        v = vector(parameters.output_weights, self.hidden_units)
        if not np.isfinite(parameters.output_bias):
            raise ValueError("output bias must be finite")
        self.input_weights, self.hidden_biases, self.output_weights = map(jnp.asarray, (w, b, v))
        self.output_bias = float(parameters.output_bias)
