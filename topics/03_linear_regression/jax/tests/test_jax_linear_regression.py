# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.linear_regression.experiment import run_experiment
from ml_scratch.numpy.linear_regression.protocol import TRAIN

from ml_scratch.jax import linear_regression as backend
from ml_scratch.numpy import linear_regression as reference


@pytest.mark.parametrize("optimizer", list(backend.Optimizer))
def test_batch_and_partial_batch_updates(optimizer):
    cfg = backend.TrainingConfig(optimizer=optimizer, batch_size=4, max_epochs=12, seed=29)
    model, other = backend.LinearRegression(1), reference.LinearRegression(1)
    np.testing.assert_allclose(
        model.fit(TRAIN, cfg).mse_per_epoch, other.fit(TRAIN, cfg).mse_per_epoch, atol=1e-14
    )
    for actual, expected in zip(model.gradient(TRAIN), model.autodiff_gradient(TRAIN), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_closed_form_and_hessian():
    model = backend.LinearRegression(1)
    model.fit_closed_form(TRAIN)
    assert model.predict([3]) == pytest.approx(7.5)
    np.testing.assert_allclose(
        backend.hessian_eigenvalue_range(TRAIN), np.linalg.eigvalsh(backend.hessian(TRAIN))
    )
    with pytest.raises(ValueError):
        model.fit_closed_form([([1], 2), ([1], 3)])
    assert [epochs for _, epochs, _ in run_experiment()] == [64, 25, 44]
