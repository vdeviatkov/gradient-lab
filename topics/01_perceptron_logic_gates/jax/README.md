# Perceptron and logic gates with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_perceptron.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.perceptron.experiment
python -m pytest topics/01_perceptron_logic_gates/jax/tests
```

A compiled `lax.scan` carries the weights and bias from one row to the next. A mistake
changes the next prediction, so these updates must stay sequential. The seeded shuffle runs
in Python and matches NumPy. Scores of zero predict class 1.
