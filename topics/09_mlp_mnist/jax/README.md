# MLP on MNIST with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_mlp_mnist.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.mlp_mnist.experiment
python -m pytest topics/09_mlp_mnist/jax/tests
```

The classifier combines the [topic 07 network](../../07_backpropagation/jax/README.md)
with [topic 08 image handling](../../08_softmax_mnist/jax/README.md). Each batch converts
class indices to one-hot targets for the manual reverse pass. The default checkpoint is
`data/mlp_mnist_best.jax.checkpoint`. The test suite restores it with the NumPy reader.
The full experiment requires [MNIST](../../../docs/getting-started.md#datasets).
