# Decision trees with JAX

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[JAX conventions](../../../docs/implementations/jax.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_jax_decision_tree.py)

```bash
python -m pip install -e ".[dev,jax]"
python -m ml_scratch.jax.decision_tree.experiment
python -m pytest topics/06_decision_tree/jax/tests
```

The [NumPy tree](../numpy/model.py) manages the preorder node arrays, stopping rules,
and pruning decisions. JAX scores every candidate split with stable sorts and cumulative
class counts, and routes rows through the tree with a compiled loop. Padding each node
to a power of two limits recompilation. Padding gets infinite feature values and zero
class counts, and the real row count masks invalid splits.
