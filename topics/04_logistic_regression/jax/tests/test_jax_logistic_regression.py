# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.logistic_regression.experiment import run_experiment
from ml_scratch.numpy.logistic_regression.protocol import TRAINING_DATA

from ml_scratch.jax import logistic_regression as backend
from ml_scratch.numpy import logistic_regression as reference


@pytest.mark.parametrize("size", [0, 1, 5])
def test_weighted_training_and_reset(size):
    cfg = backend.LogisticTrainingConfig(
        batch_size=size, positive_class_weight=2.5, max_epochs=6, seed=31
    )
    model, other = backend.BinaryLogisticRegression(1), reference.BinaryLogisticRegression(1)
    result = model.fit(TRAINING_DATA, cfg)
    assert model.fit(TRAINING_DATA, cfg) == result
    np.testing.assert_allclose(result.loss_per_epoch, other.fit(TRAINING_DATA, cfg).loss_per_epoch)
    for a, b in zip(
        model.gradient(TRAINING_DATA, 2.5), model.autodiff_gradient(TRAINING_DATA, 2.5), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1e-14)


def test_validation_and_saturation():
    model = backend.BinaryLogisticRegression(1)
    model.bias = 1000.0
    assert model.binary_cross_entropy([([0], 0)]) == 1000.0
    with pytest.raises(ValueError):
        model.predict([0], threshold=-1)
    result = run_experiment()
    assert result.selection.threshold == 0.2 and result.selected.f1 == 0.5
