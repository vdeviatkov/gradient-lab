"""Class-index SGD with explicit softmax derivatives and bounded image batches."""

import math

import numpy as np
from ml_scratch.numpy.softmax_mnist.config import (
    SoftmaxTrainingConfig,
    SoftmaxTrainingResult,
    validate_non_negative,
)
from ml_scratch.numpy.softmax_mnist.model import (
    ByteImageDataset,
    DenseDataset,
    byte_images,
    dense_examples,
)

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64, training
from ml_scratch.numpy.validation import positive_integer, vector

__all__ = ["ByteImageDataset", "DenseDataset", "byte_images", "SoftmaxRegression", "softmax"]

CHUNK = 4096


@enable_x64()
def softmax(logits):
    logits = jnp.asarray(logits, dtype=jnp.float64)
    shifted = jnp.exp(logits - jnp.max(logits, axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def _scores(flat, x):
    count = len(flat) // (x.shape[-1] + 1)
    return x @ flat[:-count].reshape(count, -1).T + flat[-count:]


def _gradient(flat, x, labels, l2):
    logits = _scores(flat, x)
    # Each row contributes p - one_hot(y). Only weights receive the L2 penalty.
    delta = softmax(logits).at[jnp.arange(len(labels)), labels].add(-1.0) / len(x)
    dw = (delta.T @ x).ravel()
    return jnp.concatenate([dw + l2 * flat[: len(dw)], delta.sum(0)])


def _losses(logits, y):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return jnp.log(jnp.exp(shifted).sum(1)) - shifted[jnp.arange(len(y)), y]


class ImageClassifier:
    """Shared dataset handling for linear and multilayer classifiers."""

    def _arrays(self, data):
        if not isinstance(data, (ByteImageDataset, DenseDataset)):
            data = dense_examples(data, self.input_size)
        raw = isinstance(data, ByteImageDataset)
        x = data.pixels if raw else np.asarray(data.x, dtype=float)
        y = np.asarray(data.labels)
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != self.input_size
            or (not raw and not np.isfinite(x).all())
        ):
            raise ValueError("expected a nonempty matrix of finite features matching the input")
        if (
            y.shape != (len(x),)
            or y.dtype.kind not in "iu"
            or (y < 0).any()
            or (y >= self.output_size).any()
        ):
            raise ValueError("labels must be integers inside the class range")
        return jnp.asarray(x), jnp.asarray(y)

    def _chunks(self, x, y):
        for start in range(0, len(x), CHUNK):
            rows = slice(start, start + CHUNK)
            yield training.features(x[rows]), y[rows]

    def _mean_loss(self, x, y, l2):
        total = sum(
            _losses(self._forward(self._flat, batch), labels).sum()
            for batch, labels in self._chunks(x, y)
        )
        penalty = 0.5 * l2 * jnp.sum(self._flat[: -self.output_size] ** 2) if l2 else 0.0
        return float(total / len(x) + penalty)

    def _predictions(self, x, y):
        return jnp.concatenate(
            [self._forward(self._flat, batch).argmax(1) for batch, _ in self._chunks(x, y)]
        )

    @enable_x64()
    def predictions(self, dataset):
        return self._predictions(*self._arrays(dataset))

    @enable_x64()
    def accuracy(self, dataset):
        x, y = self._arrays(dataset)
        return float(jnp.mean(self._predictions(x, y) == y, dtype=jnp.float64))

    @enable_x64()
    def confusion_matrix(self, dataset):
        x, y = self._arrays(dataset)
        k = self.output_size
        pairs = y * k + self._predictions(x, y)
        return jnp.bincount(pairs, length=k * k).reshape(k, k)

    @enable_x64()
    def _mean_gradient(self, dataset, *args):
        x, y = self._arrays(dataset)
        return sum(
            self._batch_gradient(self._flat, b, t, *args) * len(b) for b, t in self._chunks(x, y)
        ) / len(x)

    @enable_x64()
    def _train(self, dataset, config, result_type, *args):
        x, y = self._arrays(dataset)
        size = min(config.batch_size or len(x), len(x))
        history = []
        for order in training.permutations(len(x), size, config):
            self._flat = training.epoch(
                self._flat, x, y, order, config.learning_rate, self._batch_gradient, size, *args
            )
            loss = self._mean_loss(x, y, getattr(config, "l2_regularization", 0.0))
            if not math.isfinite(loss):
                raise ArithmeticError("training diverged to a non-finite loss")
            history.append(loss)
            if config.target_loss > 0 and loss <= config.target_loss:
                return result_type(len(history), True, tuple(history))
        return result_type(len(history), False, tuple(history))


class SoftmaxRegression(ImageClassifier):
    _forward = staticmethod(jax.jit(_scores))
    _batch_gradient = staticmethod(jax.jit(_gradient))

    @enable_x64()
    def __init__(self, feature_count, class_count):
        positive_integer(feature_count, "feature_count")
        positive_integer(class_count, "class_count")
        if class_count < 2:
            raise ValueError("class_count must be at least two")
        self.feature_count = self.input_size = feature_count
        self.class_count = self.output_size = class_count
        self.parameter_count = class_count * (feature_count + 1)
        self._flat = jnp.zeros(self.parameter_count)

    @property
    @enable_x64()
    def weights(self):
        return self._flat[: -self.class_count].reshape(self.class_count, -1)

    @property
    @enable_x64()
    def biases(self):
        return self._flat[-self.class_count :]

    def parameters(self):
        return self._flat

    @enable_x64()
    def set_parameters(self, values):
        self._flat = jnp.asarray(vector(values, self.parameter_count))

    @enable_x64()
    def scores(self, features):
        return self._forward(self._flat, vector(features, self.feature_count))

    @enable_x64()
    def predict_probabilities(self, features):
        return softmax(self.scores(features))

    @enable_x64()
    def predict(self, features):
        return int(self.scores(features).argmax())

    @enable_x64()
    def cross_entropy(self, dataset, l2_regularization=0.0):
        validate_non_negative(l2_regularization, "l2_regularization")
        return self._mean_loss(*self._arrays(dataset), l2_regularization)

    def gradient(self, dataset, l2_regularization=0.0):
        validate_non_negative(l2_regularization, "l2_regularization")
        return self._mean_gradient(dataset, l2_regularization)

    @enable_x64()
    def autodiff_gradient(self, dataset, l2_regularization=0.0):
        validate_non_negative(l2_regularization, "l2_regularization")
        x, y = self._arrays(dataset)

        def objective(flat, batch, labels):
            scores = _scores(flat, batch)
            penalty = l2_regularization * jnp.sum(flat[: -self.class_count] ** 2) / 2
            return _losses(scores, labels).mean() + penalty

        grad = jax.grad(objective)
        return sum(grad(self._flat, b, t) * len(b) for b, t in self._chunks(x, y)) / len(x)

    def fit(self, dataset, config=None):
        config = config or SoftmaxTrainingConfig()
        return self._train(dataset, config, SoftmaxTrainingResult, config.l2_regularization)
