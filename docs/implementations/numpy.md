# NumPy conventions

[Implementation guides](README.md) · [Topics and status](../../README.md#topics)

NumPy is included in the base install. Add the development tools to run tests.

```bash
python -m pip install -e ".[dev]"
python -m ml_scratch.numpy.perceptron.experiment
python -m ml_scratch.numpy.mlp.experiment
python -m ml_scratch.numpy.linear_regression.experiment
python -m ml_scratch.numpy.logistic_regression.experiment
python -m ml_scratch.numpy.pca_kmeans.experiment
python -m ml_scratch.numpy.decision_tree.experiment
python -m ml_scratch.numpy.backpropagation.experiment
python -m ml_scratch.numpy.softmax_mnist.experiment
python -m ml_scratch.numpy.mlp_mnist.experiment
python -m pytest topics/*/numpy/tests
```

Topics 01–09 own their models, experiments, README, exports, and tests under `numpy/`. The explicit
package mapping in [pyproject.toml](../../pyproject.toml) installs them as
`ml_scratch.numpy.<model>`. No source is mirrored into a second package tree. The corresponding
`ml-numpy-*` commands invoke the same experiment modules.
For example, `ml-numpy-logistic-regression` runs topic 04.

Use float64 arrays and vectorize numerical work while keeping the algorithm visible: gradients are
derived by hand (batched backpropagation is three matrix products per layer), normal equations use
explicit pivoted elimination, PCA forms the covariance explicitly and takes its eigendecomposition
from LAPACK (`np.linalg.eigh`, as in every backend), k-means implements seeding,
assignment, centroid updates, and restarts, and decision trees sweep every split with cumulative
class counts and score pruning from visited-node paths. Library solvers may serve as independent
test oracles; they do not replace the taught algorithms.

Supervised models accept `(features, target)` pairs. PCA and k-means take rectangular matrices.
Decision trees take separate feature and integer label arrays. MNIST models also accept byte
images and scale the selected rows per batch.

Topic-local `config.py` and `protocol.py` modules hold settings, results, and experiment logic
shared with other backends. [Array validation and stable numerics](../../shared/python/ml_scratch/numpy/validation.py)
are shared across NumPy topics. Import common fixtures from `ml_scratch.datasets` and
the IDX loader from `ml_scratch.mnist`.

Python's local seeded random generators preserve reference initialization and shuffle streams;
NumPy does the arithmetic. BLAS reductions and floating-point association can differ in the last
bits and can change exact ties or stopping epochs on boundary cases. Compare with tolerances,
aligned parameters, equal loss scaling, and recorded seeds. No speedup is claimed by these results.
The XOR CLI defaults to ten seeds. Use `--seeds 50` for a larger sweep.

CI installs NumPy and runs all backend tests. The tests include cross-backend comparisons, independent
central differences, pivoting and singularity, stable extreme logits, covariance/eigen residuals,
reconstruction, cluster repair, deterministic restarts, and the seeded held-out experiments.
