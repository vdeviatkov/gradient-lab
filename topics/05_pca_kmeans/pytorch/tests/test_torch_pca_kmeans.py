import pytest
import torch
from ml_scratch.numpy.pca_kmeans import KMeans as NumpyKMeans
from ml_scratch.numpy.pca_kmeans import PrincipalComponentAnalysis as NumpyPCA
from ml_scratch.numpy.pca_kmeans.experiment import run_experiment as numpy_experiment
from ml_scratch.numpy.pca_kmeans.protocol import build_dataset
from ml_scratch.pytorch.pca_kmeans import (
    KMeans,
    KMeansConfig,
    KMeansInitialization,
    PrincipalComponentAnalysis,
    cluster_purity,
    covariance_matrix,
    symmetric_eigen_decomposition,
)
from ml_scratch.pytorch.pca_kmeans.experiment import run_experiment


def test_eigenpairs_residual_orthogonality_order_and_signs():
    generator = torch.Generator().manual_seed(41)
    values = torch.randn((5, 5), generator=generator, dtype=torch.float64)
    a = values.T @ values
    decomposition = symmetric_eigen_decomposition(a)
    w, v = decomposition.eigenvalues, decomposition.eigenvectors
    torch.testing.assert_close(a @ v.T, v.T * w, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(v @ v.T, torch.eye(5, dtype=torch.float64), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(w.sum(), torch.trace(a), atol=0, rtol=1e-12)
    assert (torch.diff(w) <= 0).all()
    for row in v:
        assert row[torch.argmax(abs(row))] >= 0


def test_pca_covariance_numpy_and_reconstruction():
    data = build_dataset().train.features
    x = torch.tensor(data, dtype=torch.float64)
    torch.testing.assert_close(covariance_matrix(x), torch.cov(x.T))
    model, numpy = PrincipalComponentAnalysis(2), NumpyPCA(2)
    model.fit(x)
    numpy.fit(data)
    torch.testing.assert_close(
        model.explained_variance, torch.tensor(numpy.explained_variance, dtype=torch.float64)
    )
    torch.testing.assert_close(
        model.components, torch.tensor(numpy.components, dtype=torch.float64)
    )
    torch.testing.assert_close(
        model.transform_many(x), torch.tensor(numpy.transform_many(data), dtype=torch.float64)
    )
    assert model.reconstruction_error(x) == pytest.approx(numpy.reconstruction_error(data))
    full = PrincipalComponentAnalysis(4)
    full.fit(x)
    torch.testing.assert_close(full.inverse_transform(full.transform(x[0])), x[0])
    assert full.reconstruction_error(x) < 1e-25
    full.fit([[1, 2, 3, 4], [1, 2, 3, 4]])
    assert torch.equal(full.explained_variance_ratio, torch.zeros(4, dtype=torch.float64))


@pytest.mark.parametrize("initialization", list(KMeansInitialization))
def test_lloyd_numpy_history_restarts_and_repeatability(initialization):
    data = build_dataset().train.features
    config = KMeansConfig(initialization=initialization, seed=17, restarts=4)
    model, numpy = KMeans(3), NumpyKMeans(3)
    result, reference = model.fit(data, config), numpy.fit(data, config)
    torch.testing.assert_close(model.centroids, torch.tensor(numpy.centroids, dtype=torch.float64))
    assert model.labels.tolist() == list(numpy.labels)
    assert result.inertia == pytest.approx(reference.inertia)
    assert result.converged
    for restart in result.restarts:
        assert all(
            b <= a + 1e-10
            for a, b in zip(restart.inertia_per_iteration, restart.inertia_per_iteration[1:])
        )
    assert result.inertia == min(r.inertia for r in result.restarts)
    assert model.fit(data, config) == result
    assert [r.seed for r in result.restarts] == [17, 18, 19, 20]


def test_empty_clusters_duplicates_ties_budget_and_refit():
    model = KMeans(3)
    trained = model.fit([[0, 0]] * 5, KMeansConfig(restarts=1))
    assert trained.converged and trained.inertia == 0
    assert model.centroids.shape == (3, 2) and model.predict([0, 0]) == 0
    assert torch.equal(model.labels, model.predict_many([[0, 0]] * 5))
    trained = KMeans(3).fit(
        build_dataset().train.features, KMeansConfig(max_iterations=1, restarts=1)
    )
    assert not trained.converged and trained.iterations == 1
    model = KMeans(1)
    model.fit([[0], [2]], KMeansConfig(restarts=1))
    assert model.inertia([[0], [2]]) == pytest.approx(2)
    assert cluster_purity(torch.tensor([0, 0, 1]), torch.tensor([1, 1, 0])) == 1
    with pytest.raises(ValueError):
        cluster_purity([0.0], [1])


@pytest.mark.parametrize("bad", [[], [[1, 2], [1]], [[float("nan"), 1]], [[float("inf"), 0]]])
def test_invalid_data(bad):
    for model in (KMeans(1), PrincipalComponentAnalysis(1)):
        with pytest.raises(ValueError):
            model.fit(bad)


def test_invalid_controls_unfitted_and_overflow():
    with pytest.raises(ValueError):
        KMeans(1).predict([0])
    with pytest.raises(ValueError):
        PrincipalComponentAnalysis(1).transform([0])
    for values in ([[1, 2]], [[1, 2], [0, 1]]):
        with pytest.raises(ValueError):
            symmetric_eigen_decomposition(values)
    for config in (
        KMeansConfig(restarts=0),
        KMeansConfig(tolerance=-1),
        KMeansConfig(seed=-1),
        KMeansConfig(initialization="unknown"),
    ):
        with pytest.raises(ValueError):
            KMeans(1).fit([[0], [1]], config)
    with pytest.raises(ValueError):
        KMeans(3).fit([[0], [1]])
    with pytest.raises(ValueError):
        PrincipalComponentAnalysis(2).fit([[0], [1]])
    with pytest.raises(ArithmeticError):
        covariance_matrix([[1e308], [-1e308]])
    with pytest.raises(ArithmeticError):
        KMeans(1).fit([[1e308], [-1e308]])


def test_experiment_matches_numpy():
    result, reference = run_experiment(), numpy_experiment()
    assert result.selected_clusters == reference.selected_clusters == 3
    torch.testing.assert_close(
        torch.tensor(result.variance_ratio, dtype=torch.float64),
        torch.tensor(reference.variance_ratio, dtype=torch.float64),
    )
    torch.testing.assert_close(
        torch.tensor(result.reconstruction_errors, dtype=torch.float64),
        torch.tensor(reference.reconstruction_errors, dtype=torch.float64),
    )
    torch.testing.assert_close(
        torch.tensor(result.validation_inertia, dtype=torch.float64),
        torch.tensor(reference.validation_inertia, dtype=torch.float64),
    )
    assert result.raw.test_purity == result.projected.test_purity == 1
