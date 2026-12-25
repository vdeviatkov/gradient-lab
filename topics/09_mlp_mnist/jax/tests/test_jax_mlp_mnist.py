# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.mlp_mnist.experiment import run_experiment

from ml_scratch.jax import mlp_mnist as backend
from ml_scratch.numpy import mlp_mnist as reference


def test_class_labels_and_portable_checkpoint(tmp_path):
    layers = (backend.DenseLayer(2, 4, backend.Activation.TANH), backend.DenseLayer(4, 3))
    model, other = [
        m.ClassificationNetwork(layers, backend.Loss.SOFTMAX_CROSS_ENTROPY, seed=7)
        for m in (backend, reference)
    ]
    data = [([0, 1], 0), ([1, 1], 1), ([-1, 0], 2)]
    cfg = backend.NetworkTrainingConfig(max_epochs=4, batch_size=2, seed=9)
    np.testing.assert_allclose(
        model.fit(data, cfg).loss_per_epoch, other.fit(data, cfg).loss_per_epoch
    )
    np.testing.assert_allclose(model.gradient(data), model.autodiff_gradient(data), atol=1e-14)
    path = tmp_path / "network.checkpoint"
    model.save(path)
    restored = reference.ClassificationNetwork.load(path)
    np.testing.assert_array_equal(model.parameters(), restored.parameters())
    np.testing.assert_array_equal(model.predictions(data), restored.predictions(data))


def test_synthetic_mnist_checkpoint_selection(synthetic_mnist):
    result = run_experiment(
        synthetic_mnist,
        search_epochs=1,
        final_epochs=3,
        linear_epochs=2,
        validation_size=20,
        checkpoint=synthetic_mnist / "best.checkpoint",
        check=False,
    )
    assert result.best_epoch == result.validation_per_epoch.index(result.best_validation) + 1
    assert result.restored_validation == result.best_validation and result.checkpoint_matches
