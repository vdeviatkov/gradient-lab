# XOR multilayer perceptron with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_mlp.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.mlp.experiment
python -m pytest topics/02_xor_mlp/jax/tests
```

The forward pass applies tanh and a linear output. Training uses the hand-derived hidden
delta and a compiled loop that stops on post-update BCE. `jax.vmap` evaluates central
differences over independent perturbations. `autodiff_gradient` provides a third check.
Pass `--seeds 50` to extend the default ten-seed sweep.
