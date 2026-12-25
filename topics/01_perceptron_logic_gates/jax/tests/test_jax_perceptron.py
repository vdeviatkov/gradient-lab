# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.perceptron.experiment import run_experiment

from ml_scratch.datasets import logic_gate_dataset
from ml_scratch.jax import perceptron as backend
from ml_scratch.numpy import perceptron as reference


@pytest.mark.parametrize("gate", ["and", "or", "xor"])
@pytest.mark.parametrize("shuffle", [True, False])
def test_sequential_updates(gate, shuffle):
    rows = logic_gate_dataset(gate)
    model, expected = backend.Perceptron(2, seed=7), reference.Perceptron(2, seed=7)
    assert model.fit(rows, shuffle=shuffle) == expected.fit(rows, shuffle=shuffle)
    np.testing.assert_allclose(model.weights, expected.weights, atol=1e-14)
    assert model.bias == pytest.approx(expected.bias)
    assert model.accuracy(rows) == expected.accuracy(rows)


def test_gate_protocol_and_precision_scope():
    before = jax.config.x64_enabled
    assert [result.converged for _, result, _ in run_experiment()] == [True, True, False]
    assert backend.Perceptron(2).weights.dtype == np.float64
    assert jax.config.x64_enabled == before
    with pytest.raises(ValueError):
        backend.Perceptron(2).fit([([0, 0], 2)])
