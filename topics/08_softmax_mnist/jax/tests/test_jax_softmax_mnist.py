# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.softmax_mnist.experiment import run_experiment

from ml_scratch.jax import softmax_mnist as backend
from ml_scratch.numpy import softmax_mnist as reference


@pytest.mark.parametrize("l2", [0.0, 0.05])
def test_byte_gradient_and_partial_batch(l2):
    data = backend.byte_images([bytes([0, 255]), bytes([127, 0]), bytes([1, 4])], [1, 0, 2], 2)
    model, other = backend.SoftmaxRegression(2, 3), reference.SoftmaxRegression(2, 3)
    cfg = backend.SoftmaxTrainingConfig(max_epochs=5, batch_size=2, seed=5, l2_regularization=l2)
    np.testing.assert_allclose(
        model.fit(data, cfg).loss_per_epoch, other.fit(data, cfg).loss_per_epoch
    )
    np.testing.assert_allclose(
        model.gradient(data, l2), model.autodiff_gradient(data, l2), atol=1e-14
    )
    np.testing.assert_array_equal(model.confusion_matrix(data), other.confusion_matrix(data))
    with pytest.raises(ValueError):
        model.fit([([0, 0], 3)])


def test_synthetic_mnist(synthetic_mnist):
    result = run_experiment(
        synthetic_mnist, sweep_epochs=2, final_epochs=4, validation_size=20, check=False
    )
    assert result.test.accuracy > result.baseline_accuracy
    assert sum(map(sum, result.confusion)) == 40
