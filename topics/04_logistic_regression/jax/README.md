# Binary logistic regression with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_logistic_regression.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.logistic_regression.experiment
python -m pytest topics/04_logistic_regression/jax/tests
```

Weighted BCE uses `logaddexp` with a signed logit to avoid cancellation. Each fit starts
at zero and uses the explicit weighted residual gradient. The shared host code ranks
thresholds by validation F1, distance from 0.5, then threshold. Tests compare against
`jax.grad` and NumPy, including an incomplete last batch.
