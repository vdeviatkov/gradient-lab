# Softmax regression on MNIST with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_softmax_mnist.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.softmax_mnist.experiment
python -m pytest topics/08_softmax_mnist/jax/tests
```

A compiled mini-batch step computes probabilities after subtracting each row maximum,
subtracts one at the target class, and forms the weight and bias gradients explicitly.
Only weights receive the L2 penalty. Images stay in bytes until gathered, and evaluation
uses chunks of at most 4096 rows. Tests run on synthetic IDX files. The full experiment
requires [MNIST](../../../docs/getting-started.md#datasets).
