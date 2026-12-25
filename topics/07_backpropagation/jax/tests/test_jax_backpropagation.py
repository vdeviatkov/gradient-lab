# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.backpropagation.experiment import run_experiment
from ml_scratch.numpy.backpropagation.protocol import (
    BINARY_DATA,
    CONFIGURATIONS,
    REGRESSION_DATA,
    build_spiral,
)

from ml_scratch.jax import backpropagation as backend
from ml_scratch.numpy import backpropagation as reference


@pytest.mark.parametrize("name,layers,loss", CONFIGURATIONS)
def test_reverse_pass(name, layers, loss):
    rows = {
        backend.Loss.MEAN_SQUARED_ERROR: REGRESSION_DATA,
        backend.Loss.BINARY_CROSS_ENTROPY: BINARY_DATA,
    }.get(loss, build_spiral().train[:9])
    model = backend.FeedForwardNetwork(layers, loss, seed=20260910)
    other = reference.FeedForwardNetwork(layers, loss, seed=20260910)
    before = model.parameters()
    assert model.loss(rows) == pytest.approx(other.loss(rows))
    gradient = model.gradient(rows)
    np.testing.assert_allclose(gradient, model.autodiff_gradient(rows), atol=1e-13)
    np.testing.assert_allclose(gradient, other.gradient(rows), atol=1e-13)
    assert backend.check_network_gradient(model, rows).passed
    np.testing.assert_array_equal(before, model.parameters())


def test_deliberate_error_is_detected():
    result = run_experiment()
    assert not result.detection.passed and result.detection.worst_parameter == 7
    assert result.mlp.test > result.linear.test
