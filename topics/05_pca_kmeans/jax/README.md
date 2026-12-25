# PCA and k-means with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_pca_kmeans.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.pca_kmeans.experiment
python -m pytest topics/05_pca_kmeans/jax/tests
```

JAX centers rows and forms sample covariance before `jax.numpy.linalg.eigh`. Eigenvectors
are ordered by descending variance with the largest-magnitude coordinate positive.
[Clustering](kmeans.py) shares seeded initialization with NumPy. Each compiled Lloyd step
uses indexed reductions, repairing empty clusters in order by moving the farthest row
from a cluster with at least two members. Inertia is recomputed after each update.
