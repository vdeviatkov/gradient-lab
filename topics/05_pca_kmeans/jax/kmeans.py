"""Vectorized Lloyd assignments and centroid reductions, with explicit k-means++ seeding."""

import random

import numpy as np
from ml_scratch.numpy.pca_kmeans.config import (
    KMeansConfig,
    KMeansInitialization,
    KMeansRestartSummary,
    KMeansTrainingResult,
)
from ml_scratch.numpy.pca_kmeans.kmeans import _initialize
from ml_scratch.numpy.pca_kmeans.kmeans import cluster_purity as cluster_purity

import jax
import jax.numpy as jnp
from ml_scratch.jax import enable_x64
from ml_scratch.numpy.validation import matrix, positive_integer, vector


def _assign(x, centers):
    # Direct differences preserve small distances between large nearby points.
    distances = jnp.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
    labels = distances.argmin(1)
    return labels, distances.min(1), jnp.isfinite(distances).all()


@jax.jit
def _lloyd(x, centers):
    labels, errors, finite = _assign(x, centers)
    counts = jnp.bincount(labels, length=len(centers))

    def repair(k, state):
        ids, sizes = state

        # A singleton cannot donate. Newly filled clusters have size one, so
        # repeated repairs always select distinct rows even when all errors tie.
        def move(state):
            ids, sizes = state
            row = jnp.argmax(jnp.where(sizes[ids] > 1, errors, -jnp.inf))
            return ids.at[row].set(k), sizes.at[ids[row]].add(-1).at[k].set(1)

        return jax.lax.cond(sizes[k] == 0, move, lambda st: st, state)

    labels, counts = jax.lax.fori_loop(0, len(centers), repair, (labels, counts))
    sums = jnp.zeros_like(centers).at[labels].add(x)
    updated = sums / counts[:, None]
    movement = jnp.sum((updated - centers) ** 2)
    labels, errors, valid = _assign(x, updated)
    inertia = jnp.where(finite & valid, errors.sum(), jnp.inf)
    return updated, labels, movement, inertia


def _closest(x, centers):
    labels, errors, finite = _assign(jnp.asarray(x), centers)
    if not finite:
        raise ArithmeticError("distances overflowed; rescale the features")
    return labels, errors


class KMeans:
    def __init__(self, cluster_count):
        positive_integer(cluster_count, "cluster_count")
        self.cluster_count = cluster_count
        self.centroids = self.labels = None

    @property
    def fitted(self):
        return self.centroids is not None

    def _require_fitted(self):
        if not self.fitted:
            raise ValueError("model must be fitted first")

    @enable_x64()
    def predict(self, sample):
        self._require_fitted()
        row = vector(sample, self.centroids.shape[1])
        return int(_closest(row[None, :], self.centroids)[0][0])

    @enable_x64()
    def predict_many(self, data):
        self._require_fitted()
        return _closest(matrix(data, self.centroids.shape[1]), self.centroids)[0]

    @enable_x64()
    def inertia(self, data):
        self._require_fitted()
        total = float(_closest(matrix(data, self.centroids.shape[1]), self.centroids)[1].sum())
        if not np.isfinite(total):
            raise ArithmeticError("inertia overflowed; rescale the features")
        return total

    @enable_x64()
    def fit(self, data, config=KMeansConfig()):
        x = matrix(data)
        if self.cluster_count > len(x):
            raise ValueError("cluster_count must not exceed the sample count")
        positive_integer(config.max_iterations, "max_iterations")
        positive_integer(config.restarts, "restarts")
        if not isinstance(config.initialization, KMeansInitialization):
            raise ValueError("unknown initialization")
        if not np.isfinite(config.tolerance) or config.tolerance < 0:
            raise ValueError("tolerance must be finite and non-negative")
        if type(config.seed) is not int or not 0 <= config.seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        samples = jnp.asarray(x)
        summaries, best_inertia, best_restart = [], float("inf"), 0
        best_centroids = best_labels = None
        for restart in range(config.restarts):
            seed = (config.seed + restart) & 0xFFFFFFFF
            centroids = _initialize(
                x, self.cluster_count, config.initialization, random.Random(seed)
            )
            centroids = jnp.asarray(centroids)
            history, converged = [], False
            for iteration in range(1, config.max_iterations + 1):
                centroids, labels, movement, inertia = _lloyd(samples, centroids)
                inertia = float(inertia)
                if not np.isfinite(inertia):
                    raise ArithmeticError("inertia overflowed; rescale the features")
                history.append(inertia)
                if movement <= config.tolerance:
                    converged = True
                    break
            summaries.append(
                KMeansRestartSummary(seed, inertia, iteration, converged, tuple(history))
            )
            if inertia < best_inertia:
                best_inertia, best_restart = inertia, restart
                best_centroids = centroids.copy()
                best_labels = labels
        self.centroids, self.labels = best_centroids, best_labels
        best = summaries[best_restart]
        return KMeansTrainingResult(
            best.inertia, best.iterations, best.converged, best_restart, tuple(summaries)
        )
