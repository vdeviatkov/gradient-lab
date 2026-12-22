"""PCA using explicit sample covariance and LAPACK's symmetric eigensolver (torch.linalg.eigh)."""

from dataclasses import dataclass

import torch

from ml_scratch.pytorch.validation import matrix, positive_integer, vector, zeros


@dataclass(frozen=True)
class SymmetricEigenDecomposition:
    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor  # One eigenvector per row, descending eigenvalue.


def covariance_matrix(data):
    x = matrix(data)
    if len(x) < 2:
        raise ValueError("covariance requires at least two samples")
    centered = x - x.mean(dim=0)
    covariance = centered.T @ centered / (len(x) - 1)
    if not torch.isfinite(covariance).all():
        raise ArithmeticError("covariance overflowed; rescale the features")
    return covariance


def symmetric_eigen_decomposition(values):
    """LAPACK's syevd via torch.linalg.eigh, with descending eigenvalues and canonical signs."""
    a = matrix(values)
    size = len(a)
    if a.shape != (size, size):
        raise ValueError("matrix must be square")
    if torch.any(
        torch.abs(a - a.T) > 1e-9 * torch.clamp_min(torch.maximum(torch.abs(a), torch.abs(a.T)), 1)
    ):
        raise ValueError("matrix must be symmetric")
    eigenvalues, columns = torch.linalg.eigh(0.5 * a + 0.5 * a.T)
    if not (torch.isfinite(eigenvalues).all() and torch.isfinite(columns).all()):
        raise ArithmeticError("eigendecomposition overflowed; rescale the matrix")
    # Descending eigenvalues; the stable sort keeps LAPACK's ascending index for ties.
    order = torch.argsort(-eigenvalues, stable=True)
    directions = columns[:, order].T.clone()
    dominant = torch.argmax(torch.abs(directions), dim=1)
    signs = torch.where(directions[torch.arange(size), dominant] < 0, -1, 1)
    return SymmetricEigenDecomposition(eigenvalues[order].clone(), directions * signs[:, None])


class PrincipalComponentAnalysis:
    def __init__(self, component_count):
        positive_integer(component_count, "component_count")
        self.component_count = component_count
        self.mean = self.components = self.explained_variance = self.explained_variance_ratio = None
        self.total_variance = 0.0

    @property
    def fitted(self):
        return self.mean is not None

    def _require_fitted(self):
        if not self.fitted:
            raise ValueError("model must be fitted first")

    @torch.no_grad()
    def fit(self, data):
        x = matrix(data)
        if self.component_count > x.shape[1]:
            raise ValueError("component_count must not exceed the feature count")
        decomposition = symmetric_eigen_decomposition(covariance_matrix(x))
        variances = torch.clamp_min(decomposition.eigenvalues, 0)
        total = float(variances.sum())
        self.mean = x.mean(dim=0)
        self.components = decomposition.eigenvectors[: self.component_count].clone()
        self.explained_variance = variances[: self.component_count].clone()
        self.total_variance = total
        self.explained_variance_ratio = (
            self.explained_variance / total if total else zeros(self.component_count)
        )

    def transform(self, sample):
        self._require_fitted()
        return (vector(sample, len(self.mean)) - self.mean) @ self.components.T

    def transform_many(self, data):
        self._require_fitted()
        return (matrix(data, len(self.mean)) - self.mean) @ self.components.T

    def inverse_transform(self, projection):
        self._require_fitted()
        return vector(projection, self.component_count) @ self.components + self.mean

    def reconstruction_error(self, data):
        self._require_fitted()
        x = matrix(data, len(self.mean))
        reconstructed = ((x - self.mean) @ self.components.T) @ self.components + self.mean
        return float(torch.mean((x - reconstructed) ** 2))
