# Linear regression with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_linear_regression.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.linear_regression.experiment
python -m pytest topics/03_linear_regression/jax/tests
```

JAX forms the normal equations, then the shared NumPy elimination routine solves them
with partial pivoting. JAX power iteration on the Hessian and its shifted matrix estimates
the spectral endpoints. Full batches use a compiled stopping loop. Smaller batches follow
the seeded Python permutation. Gradients differentiate full MSE, twice the C++ half-MSE
gradient on the same batch.
