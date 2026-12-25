"""PCA with sample covariance and a symmetric eigendecomposition in JAX."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64
from ml_scratch.numpy.validation import matrix, positive_integer, vector


@dataclass(frozen=True)
class SymmetricEigenDecomposition:
    eigenvalues: jax.Array
    eigenvectors: jax.Array  # One eigenvector per row, descending eigenvalue.


@enable_x64()
def covariance_matrix(data):
    x = jnp.asarray(matrix(data))
    if len(x) < 2:
        raise ValueError("covariance requires at least two samples")
    centered = x - x.mean(axis=0)
    covariance = centered.T @ centered / (len(x) - 1)
    if not jnp.isfinite(covariance).all():
        raise ArithmeticError("covariance overflowed; rescale the features")
    return covariance


@enable_x64()
def symmetric_eigen_decomposition(values):
    """Descending eigenvalues and canonical signs via jax.numpy.linalg.eigh."""
    a = jnp.asarray(matrix(values))
    size = len(a)
    if a.shape != (size, size):
        raise ValueError("matrix must be square")
    if jnp.any(jnp.abs(a - a.T) > 1e-9 * jnp.maximum(1, jnp.maximum(jnp.abs(a), jnp.abs(a.T)))):
        raise ValueError("matrix must be symmetric")
    eigenvalues, columns = jnp.linalg.eigh(0.5 * a + 0.5 * a.T, symmetrize_input=False)
    if not (jnp.isfinite(eigenvalues).all() and jnp.isfinite(columns).all()):
        raise ArithmeticError("eigendecomposition overflowed; rescale the matrix")
    # Descending eigenvalues; the stable sort keeps LAPACK's ascending index for ties.
    order = jnp.argsort(-eigenvalues, stable=True)
    directions = columns[:, order].T.copy()
    dominant = jnp.argmax(jnp.abs(directions), axis=1)
    signs = jnp.where(directions[jnp.arange(size), dominant] < 0, -1, 1)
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

    @enable_x64()
    def fit(self, data):
        x = jnp.asarray(matrix(data))
        if self.component_count > x.shape[1]:
            raise ValueError("component_count must not exceed the feature count")
        decomposition = symmetric_eigen_decomposition(covariance_matrix(x))
        variances = jnp.maximum(0, decomposition.eigenvalues)
        total = float(variances.sum())
        self.mean = x.mean(axis=0)
        self.components = decomposition.eigenvectors[: self.component_count].copy()
        self.explained_variance = variances[: self.component_count].copy()
        self.total_variance = total
        self.explained_variance_ratio = (
            self.explained_variance / total if total else jnp.zeros(self.component_count)
        )

    @enable_x64()
    def transform(self, sample):
        self._require_fitted()
        return (vector(sample, len(self.mean)) - self.mean) @ self.components.T

    @enable_x64()
    def transform_many(self, data):
        self._require_fitted()
        return (matrix(data, len(self.mean)) - self.mean) @ self.components.T

    @enable_x64()
    def inverse_transform(self, projection):
        self._require_fitted()
        return vector(projection, self.component_count) @ self.components + self.mean

    @enable_x64()
    def reconstruction_error(self, data):
        self._require_fitted()
        x = matrix(data, len(self.mean))
        reconstructed = ((x - self.mean) @ self.components.T) @ self.components + self.mean
        return float(jnp.mean((x - reconstructed) ** 2))
