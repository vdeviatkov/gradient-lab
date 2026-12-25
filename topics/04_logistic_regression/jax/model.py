"""Weighted binary logistic regression with explicit array gradients."""

import numpy as np
from ml_scratch.numpy.logistic_regression.config import (
    LogisticTrainingConfig,
    LogisticTrainingResult,
)
from ml_scratch.numpy.logistic_regression.model import _probabilities, classification_metrics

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


def _loss(params, x, y, weight):
    w, b = params
    scores = x @ w + b
    return jnp.mean(
        jnp.where(y == 1, weight, 1.0) * jnp.logaddexp(0.0, jnp.where(y == 1, -scores, scores))
    )


def _gradient(params, x, y, weight):
    w, b = params
    delta = (jax.nn.sigmoid(x @ w + b) - y) * jnp.where(y == 1, weight, 1.0)
    return x.T @ delta / len(x), delta.mean()


class BinaryLogisticRegression:
    @enable_x64()
    def __init__(self, feature_count):
        positive_integer(feature_count, "feature_count")
        self.feature_count = feature_count
        self.weights, self.bias = jnp.zeros(feature_count), 0.0

    @enable_x64()
    def decision_score(self, features):
        return float(vector(features, self.feature_count) @ self.weights + self.bias)

    @enable_x64()
    def predict_probability(self, features):
        return float(jax.nn.sigmoid(self.decision_score(features)))

    @enable_x64()
    def predict_probabilities(self, features):
        return jax.nn.sigmoid(matrix(features, self.feature_count) @ self.weights + self.bias)

    @enable_x64()
    def predict(self, features, threshold=0.5):
        _probabilities(threshold)
        return int(self.predict_probability(features) >= threshold)

    @enable_x64()
    def binary_cross_entropy(self, data, positive_class_weight=1.0):
        positive(positive_class_weight, "positive_class_weight")
        x, y = dataset(data, self.feature_count, binary=True)
        return float(_loss((self.weights, self.bias), x, y, positive_class_weight))

    @enable_x64()
    def gradient(self, data, positive_class_weight=1.0):
        positive(positive_class_weight, "positive_class_weight")
        return _gradient(
            (self.weights, self.bias),
            *dataset(data, self.feature_count, binary=True),
            positive_class_weight,
        )

    @enable_x64()
    def autodiff_gradient(self, data, positive_class_weight=1.0):
        positive(positive_class_weight, "positive_class_weight")
        return jax.grad(_loss)(
            (self.weights, self.bias),
            *dataset(data, self.feature_count, binary=True),
            positive_class_weight,
        )

    @enable_x64()
    def evaluate(self, data, threshold=0.5):
        _probabilities(threshold)
        x, y = dataset(data, self.feature_count, binary=True)
        return classification_metrics(y, self.predict_probabilities(x) >= threshold)

    @enable_x64()
    def fit(self, data, config=LogisticTrainingConfig()):
        x, y = dataset(data, self.feature_count, binary=True)
        positive(config.positive_class_weight, "positive_class_weight")
        positive(config.learning_rate, "learning_rate")
        positive_integer(config.max_epochs, "max_epochs")
        if type(config.batch_size) is not int or config.batch_size < 0:
            raise ValueError("batch_size must be a non-negative integer")
        if not np.isfinite(config.target_loss) or config.target_loss < 0:
            raise ValueError("target_loss must be finite and non-negative")
        self.weights, self.bias = jnp.zeros(self.feature_count), 0.0
        x, y = jnp.asarray(x), jnp.asarray(y)
        size = min(config.batch_size or len(x), len(x))
        params = self.weights, self.bias
        history = []
        for order in training.permutations(len(x), size, config):
            params = training.epoch(
                params,
                x,
                y,
                order,
                config.learning_rate,
                _gradient,
                size,
                config.positive_class_weight,
            )
            loss = float(_loss(params, x, y, config.positive_class_weight))
            if not np.isfinite(loss):
                raise RuntimeError("training diverged to a non-finite loss")
            history.append(loss)
            if config.target_loss > 0 and loss <= config.target_loss:
                break
        self.weights, self.bias = params[0], float(params[1])
        return LogisticTrainingResult(
            len(history),
            config.target_loss > 0 and history[-1] <= config.target_loss,
            tuple(history),
        )
