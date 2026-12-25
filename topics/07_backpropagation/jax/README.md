# Backpropagation and gradient checking with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_backpropagation.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.backpropagation.experiment
python -m pytest topics/07_backpropagation/jax/tests
```

The compiled forward and reverse passes specialize on the layer tuple and loss. Each
backward step forms `delta.T @ inputs` and propagates `delta @ weights` through the
activation derivative. Weights and biases use the flat C++ checkpoint order.
[Gradient checks](gradient_check.py) map perturbations in groups of 16. The test suite
compares the manual pass with both finite differences and `jax.grad`.
