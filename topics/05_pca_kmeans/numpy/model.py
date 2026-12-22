"""PCA using explicit sample covariance and LAPACK's symmetric eigensolver (numpy.linalg.eigh)."""

from dataclasses import dataclass

import numpy as np
from ml_scratch.numpy.validation import matrix, positive_integer, vector


@dataclass(frozen=True)
class SymmetricEigenDecomposition:
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray  # One eigenvector per row, descending eigenvalue.


def covariance_matrix(data):
    x = matrix(data)
    if len(x) < 2:
        raise ValueError("covariance requires at least two samples")
    with np.errstate(over="ignore", invalid="ignore"):
        centered = x - x.mean(axis=0)
        covariance = centered.T @ centered / (len(x) - 1)
    if not np.isfinite(covariance).all():
        raise ArithmeticError("covariance overflowed; rescale the features")
    return covariance


def symmetric_eigen_decomposition(values):
    """LAPACK's dsyevd via numpy.linalg.eigh, with descending eigenvalues and canonical signs."""
    a = matrix(values)
    size = len(a)
    if a.shape != (size, size):
        raise ValueError("matrix must be square")
    if np.any(np.abs(a - a.T) > 1e-9 * np.maximum(1, np.maximum(np.abs(a), np.abs(a.T)))):
        raise ValueError("matrix must be symmetric")
    with np.errstate(over="ignore", invalid="ignore"):
        eigenvalues, columns = np.linalg.eigh(0.5 * a + 0.5 * a.T)
    if not (np.isfinite(eigenvalues).all() and np.isfinite(columns).all()):
        raise ArithmeticError("eigendecomposition overflowed; rescale the matrix")
    # Descending eigenvalues; the stable sort keeps LAPACK's ascending index for ties.
    order = np.argsort(-eigenvalues, kind="stable")
    directions = columns[:, order].T.copy()
    dominant = np.argmax(np.abs(directions), axis=1)
    signs = np.where(directions[np.arange(size), dominant] < 0, -1, 1)
    return SymmetricEigenDecomposition(eigenvalues[order].copy(), directions * signs[:, None])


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

    def fit(self, data):
        x = matrix(data)
        if self.component_count > x.shape[1]:
            raise ValueError("component_count must not exceed the feature count")
        decomposition = symmetric_eigen_decomposition(covariance_matrix(x))
        variances = np.maximum(0, decomposition.eigenvalues)
        total = float(variances.sum())
        self.mean = x.mean(axis=0)
        self.components = decomposition.eigenvectors[: self.component_count].copy()
        self.explained_variance = variances[: self.component_count].copy()
        self.total_variance = total
        self.explained_variance_ratio = (
            self.explained_variance / total if total else np.zeros(self.component_count)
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
        return float(np.mean((x - reconstructed) ** 2))
