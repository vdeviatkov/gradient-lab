# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.mlp.experiment import run_experiment

from ml_scratch.datasets import logic_gate_dataset
from ml_scratch.jax import mlp as backend
from ml_scratch.numpy import mlp as reference


def test_chain_rule_and_stopping():
    data = logic_gate_dataset("xor")
    model, other = backend.XorMlp(seed=7), reference.XorMlp(seed=7)
    snapshot = model.parameters
    manual = model.gradient(data)
    for check in (
        model.numerical_gradient(data),
        model.autodiff_gradient(data),
        other.gradient(data),
    ):
        for name in ("input_weights", "hidden_biases", "output_weights", "output_bias"):
            np.testing.assert_allclose(getattr(manual, name), getattr(check, name), atol=1e-9)
    assert model.parameters == snapshot
    result = model.fit(data)
    assert result.epochs == other.fit(data).epochs == 344
    assert model.accuracy(data) == 1
    assert not backend.XorMlp(1).fit(data, max_epochs=10).converged
    with pytest.raises(ValueError):
        model.numerical_gradient(data, epsilon=0)


def test_width_protocol():
    result, widths, error = run_experiment(seeds=1)
    assert result.converged and widths[0] == (1, 0) and error < 1e-7
