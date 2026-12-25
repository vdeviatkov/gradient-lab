"""Online perceptron with vectorized feature updates and batch prediction."""

import random

from ml_scratch.numpy.perceptron.config import TrainingResult

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64
from ml_scratch.numpy.validation import dataset, matrix, positive, positive_integer, vector


@jax.jit
def _epoch(weights, bias, x, y, rate):
    # Each example observes the previous update, so a parallel batch reduction is incorrect.
    def update(state, sample):
        w, b = state
        row, target = sample
        error = target - (row @ w + b >= 0)
        return (w + rate * error * row, b + rate * error), error != 0

    (weights, bias), errors = jax.lax.scan(update, (weights, bias), (x, y))
    return weights, bias, errors.sum()


class Perceptron:
    @enable_x64()
    def __init__(self, feature_count, learning_rate=0.1, seed=0):
        positive_integer(feature_count, "feature_count")
        positive(learning_rate, "learning_rate")
        self.feature_count, self.learning_rate, self.seed = feature_count, learning_rate, seed
        self._random = random.Random(seed)
        self.weights = jnp.array([self._random.uniform(-0.5, 0.5) for _ in range(feature_count)])
        self.bias = self._random.uniform(-0.5, 0.5)

    @enable_x64()
    def decision_score(self, features):
        return float(vector(features, self.feature_count) @ self.weights + self.bias)

    @enable_x64()
    def predict(self, features):
        return int(self.decision_score(features) >= 0)

    @enable_x64()
    def predict_many(self, examples):
        return (matrix(list(examples), self.feature_count) @ self.weights + self.bias >= 0).astype(
            int
        )

    @enable_x64()
    def fit(self, data, *, max_epochs=100, shuffle=True):
        x, y = dataset(data, self.feature_count, binary=True)
        positive_integer(max_epochs, "max_epochs")
        order = list(range(len(x)))
        history = []
        for epoch in range(1, max_epochs + 1):
            if shuffle:
                self._random.shuffle(order)
            self.weights, bias, mistakes = _epoch(
                self.weights, self.bias, x[order], y[order], self.learning_rate
            )
            self.bias = float(bias)
            history.append(int(mistakes))
            if mistakes == 0:
                return TrainingResult(epoch, True, tuple(history))
        return TrainingResult(max_epochs, False, tuple(history))

    @enable_x64()
    def accuracy(self, data):
        x, y = dataset(data, self.feature_count, binary=True)
        return float(jnp.mean((x @ self.weights + self.bias >= 0) == y, dtype=jnp.float64))
