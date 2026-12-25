"""Dense networks with an explicit reverse pass and immutable flat parameters."""

import math
from functools import lru_cache

from ml_scratch.numpy.backpropagation.checkpoint import load_checkpoint, save_checkpoint
from ml_scratch.numpy.backpropagation.config import (
    Activation,
    Loss,
    NetworkTrainingConfig,
    NetworkTrainingResult,
    initial_parameters,
    validate_architecture,
)

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64, training
from ml_scratch.numpy.validation import matrix, vector


def _unpack(flat, layers):
    offset = 0
    for layer in layers:
        end = offset + layer.input_size * layer.output_size
        yield (
            flat[offset:end].reshape(layer.output_size, layer.input_size),
            flat[end : end + layer.output_size],
        )
        offset = end + layer.output_size


def _activate(x, kind):
    if kind is Activation.TANH:
        return jnp.tanh(x)
    if kind is Activation.SIGMOID:
        return jax.nn.sigmoid(x)
    if kind is Activation.RELU:
        return jax.nn.relu(x)
    return x


def _slope(a, kind):
    if kind is Activation.TANH:
        return 1 - a * a
    if kind is Activation.SIGMOID:
        return a * (1 - a)
    if kind is Activation.RELU:
        return a > 0
    return 1.0


@lru_cache(maxsize=64)
def kernels(layers, loss):
    """Specialize once per architecture. Parameters remain dynamic across fits and seeds."""

    def forward(flat, x):
        values = [x]
        for layer, (w, b) in zip(layers, _unpack(flat, layers), strict=True):
            values.append(_activate(values[-1] @ w.T + b, layer.activation))
        return values

    def objective(flat, x, y):
        a = forward(flat, x)[-1]
        if loss is Loss.MEAN_SQUARED_ERROR:
            return jnp.mean((a - y) ** 2)
        if loss is Loss.BINARY_CROSS_ENTROPY:
            return jnp.mean(jnp.logaddexp(0.0, a) - a * y)
        return -jnp.mean(jnp.sum(y * jax.nn.log_softmax(a), axis=1))

    def gradient(flat, x, y):
        values = forward(flat, x)
        a = values[-1]
        if loss is Loss.MEAN_SQUARED_ERROR:
            delta = 2 * (a - y) * _slope(a, layers[-1].activation) / a.size
        elif loss is Loss.BINARY_CROSS_ENTROPY:
            delta = (jax.nn.sigmoid(a) - y) / a.size
        else:
            # Include total target mass for soft targets that need not sum to one.
            delta = (y.sum(axis=1, keepdims=True) * jax.nn.softmax(a) - y) / len(x)
        parts = []
        weights = list(_unpack(flat, layers))
        for i in reversed(range(len(layers))):
            # Reverse the parts at the end to restore W,b order in the checkpoint.
            parts.extend([delta.sum(axis=0), (delta.T @ values[i]).ravel()])
            if i:
                delta = (delta @ weights[i][0]) * _slope(values[i], layers[i - 1].activation)
        return jnp.concatenate(parts[::-1])

    return jax.jit(lambda p, x: forward(p, x)[-1]), jax.jit(objective), jax.jit(gradient)


class FeedForwardNetwork:
    @enable_x64()
    def __init__(self, layers, loss, seed=0):
        self.layers = validate_architecture(layers, loss)
        self.loss_function = loss
        self._flat = jnp.asarray(initial_parameters(self.layers, seed))
        self._forward, self._loss, self._gradient = kernels(self.layers, loss)

    @property
    def parameter_count(self):
        return len(self._flat)

    @property
    def input_size(self):
        return self.layers[0].input_size

    @property
    def output_size(self):
        return self.layers[-1].output_size

    @property
    @enable_x64()
    def weights(self):
        return tuple(w for w, _ in _unpack(self._flat, self.layers))

    @property
    @enable_x64()
    def biases(self):
        return tuple(b for _, b in _unpack(self._flat, self.layers))

    def parameters(self):
        return self._flat

    @enable_x64()
    def set_parameters(self, values):
        self._flat = jnp.asarray(vector(values, self.parameter_count))

    def save(self, path):
        save_checkpoint(path, self.layers, self.loss_function, self._flat.tolist())

    @classmethod
    def load(cls, path):
        layers, loss, values = load_checkpoint(path)
        model = cls(layers, loss)
        model.set_parameters(values)
        return model

    def _validate(self, dataset):
        pairs = list(dataset)
        x = matrix([row for row, _ in pairs], self.input_size)
        y = matrix([target for _, target in pairs], self.output_size)
        return jnp.asarray(x), jnp.asarray(y)

    @enable_x64()
    def forward(self, features):
        return self._forward(self._flat, vector(features, self.input_size))

    @enable_x64()
    def forward_many(self, features):
        return self._forward(self._flat, matrix(features, self.input_size))

    @enable_x64()
    def predict(self, features):
        outputs = self.forward(features)
        if self.loss_function is Loss.SOFTMAX_CROSS_ENTROPY:
            return jax.nn.softmax(outputs)
        if self.loss_function is Loss.BINARY_CROSS_ENTROPY:
            return jax.nn.sigmoid(outputs)
        return outputs

    @enable_x64()
    def predict_class(self, features):
        return int(self.forward(features).argmax())

    @enable_x64()
    def loss(self, dataset):
        return float(self._loss(self._flat, *self._validate(dataset)))

    @enable_x64()
    def accuracy(self, dataset):
        x, y = self._validate(dataset)
        return float(
            jnp.mean(self._forward(self._flat, x).argmax(1) == y.argmax(1), dtype=jnp.float64)
        )

    @enable_x64()
    def gradient(self, dataset):
        return self._gradient(self._flat, *self._validate(dataset))

    @enable_x64()
    def autodiff_gradient(self, dataset):
        return jax.grad(self._loss)(self._flat, *self._validate(dataset))

    @enable_x64()
    def fit(self, dataset, config=None):
        config = config or NetworkTrainingConfig()
        x, y = self._validate(dataset)
        size = min(config.batch_size or len(x), len(x))
        history = []
        for order in training.permutations(len(x), size, config):
            self._flat = training.epoch(
                self._flat, x, y, order, config.learning_rate, self._gradient, size
            )
            loss = float(self._loss(self._flat, x, y))
            if not math.isfinite(loss):
                raise ArithmeticError("training diverged to a non-finite loss")
            history.append(loss)
            if config.target_loss > 0 and loss <= config.target_loss:
                return NetworkTrainingResult(len(history), True, tuple(history))
        return NetworkTrainingResult(len(history), False, tuple(history))
