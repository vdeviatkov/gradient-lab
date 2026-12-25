# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.pca_kmeans.experiment import run_experiment
from ml_scratch.numpy.pca_kmeans.protocol import build_dataset

from ml_scratch.jax import pca_kmeans as backend
from ml_scratch.numpy import pca_kmeans as reference


def test_pca_spectrum_and_reconstruction():
    x = np.array(build_dataset().train.features)
    model = backend.PrincipalComponentAnalysis(4)
    model.fit(x)
    assert isinstance(model.components, jax.Array)
    w, v = map(np.asarray, (model.explained_variance, model.components))
    np.testing.assert_allclose(np.cov(x.T) @ v.T, v.T * w, atol=1e-12)
    np.testing.assert_allclose(v @ v.T, np.eye(4), atol=1e-12)
    assert model.reconstruction_error(x) < 1e-24
    with pytest.raises(ValueError):
        backend.symmetric_eigen_decomposition([[1, 0], [1, 1]])


@pytest.mark.parametrize("init", list(backend.KMeansInitialization))
def test_restarts_and_empty_cluster_repair(init):
    x = build_dataset().train.features
    cfg = backend.KMeansConfig(initialization=init, restarts=3, seed=17)
    model, other = backend.KMeans(3), reference.KMeans(3)
    result = model.fit(x, cfg)
    assert result.inertia == pytest.approx(other.fit(x, cfg).inertia)
    np.testing.assert_array_equal(model.labels, other.labels)
    assert result == model.fit(x, cfg)
    assert model.fit([[0, 0]] * 5, cfg).inertia == 0
    assert model.predict([0, 0]) == 0


def test_validation_elbow():
    result = run_experiment()
    assert result.selected_clusters == 3 and result.projected.test_purity == 1
