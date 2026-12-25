# JAX conventions

[Implementation guides](README.md) · [Topic status](../../README.md#topics)

Install the optional CPU backend in the project environment from the repository root.

```bash
python -m pip install -e ".[dev,jax]"
ml-jax-logistic-regression
python -m pytest topics/*/jax/tests
```

Each command also runs as a module, for example
`python -m ml_scratch.jax.logistic_regression.experiment`. Pass `--help` for options.
Topics 08 and 09 require [MNIST](../getting-started.md#datasets) for their full experiments.
Their tests use small synthetic IDX files.

| Topic | Command | Source and tests |
|---|---|---|
| 01 | `ml-jax-perceptron` | [Guide](../../topics/01_perceptron_logic_gates/jax/README.md) |
| 02 | `ml-jax-mlp` | [Guide](../../topics/02_xor_mlp/jax/README.md) |
| 03 | `ml-jax-linear-regression` | [Guide](../../topics/03_linear_regression/jax/README.md) |
| 04 | `ml-jax-logistic-regression` | [Guide](../../topics/04_logistic_regression/jax/README.md) |
| 05 | `ml-jax-pca-kmeans` | [Guide](../../topics/05_pca_kmeans/jax/README.md) |
| 06 | `ml-jax-decision-tree` | [Guide](../../topics/06_decision_tree/jax/README.md) |
| 07 | `ml-jax-backpropagation` | [Guide](../../topics/07_backpropagation/jax/README.md) |
| 08 | `ml-jax-softmax-mnist` | [Guide](../../topics/08_softmax_mnist/jax/README.md) |
| 09 | `ml-jax-mlp-mnist` | [Guide](../../topics/09_mlp_mnist/jax/README.md) |

## Numerical and implementation choices

The public model objects hold the current parameters. Compiled functions take arrays as
inputs and return new values. Calls enable float64 locally and restore the caller's precision
setting on return. When performing further JAX operations on those arrays, use
`with ml_scratch.jax.enable_x64():` to preserve double precision.

Python controls the seeded permutations so the samples in each batch match the NumPy
experiments. The [training loops](../../shared/python/ml_scratch/jax/training.py) compile
sequential updates with `lax.scan` and use the true final batch size. Full-batch runs for
topics 02 and 03 use `lax.while_loop` to stop at the first qualifying epoch.

Models use explicit derivatives for training. Topics 02–04 and 07–09 expose
`autodiff_gradient` for independent checks with `jax.grad`. Topics reuse NumPy input
validation, experiment protocols and selected host algorithms. Each topic guide identifies
the numerical work done by JAX. The reported runs use the CPU. Compilation and reduction
order can affect timing and final digits, particularly for ill-conditioned systems.
