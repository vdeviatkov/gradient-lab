"""Adapt topic 07 to class indices while keeping the full image array in bytes."""

from functools import lru_cache

from ml_scratch.jax.backpropagation import (
    FeedForwardNetwork,
    Loss,
    NetworkTrainingConfig,
    NetworkTrainingResult,
)
from ml_scratch.jax.softmax_mnist.model import ImageClassifier
from ml_scratch.numpy.softmax_mnist.model import dense_examples

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64

__all__ = ["ClassificationNetwork", "dense_examples"]


@lru_cache(maxsize=64)
def _class_gradient(gradient, count):
    @jax.jit
    def batch(flat, x, y):
        return gradient(flat, x, jax.nn.one_hot(y, count, dtype=jnp.float64))

    return batch


class ClassificationNetwork(ImageClassifier, FeedForwardNetwork):
    def __init__(self, layers, loss, seed=0):
        if loss is not Loss.SOFTMAX_CROSS_ENTROPY:
            raise ValueError("class labels require softmax cross-entropy")
        super().__init__(layers, loss, seed)
        self._batch_gradient = _class_gradient(self._gradient, self.output_size)

    @enable_x64()
    def loss(self, dataset):
        return self._mean_loss(*self._arrays(dataset), 0.0)

    def gradient(self, dataset):
        return self._mean_gradient(dataset)

    @enable_x64()
    def autodiff_gradient(self, dataset):
        x, y = self._arrays(dataset)
        grad = jax.grad(self._loss)
        return sum(
            grad(self._flat, b, jax.nn.one_hot(t, self.output_size)) * len(b)
            for b, t in self._chunks(x, y)
        ) / len(x)

    def fit(self, dataset, config=None):
        return self._train(dataset, config or NetworkTrainingConfig(), NetworkTrainingResult)
