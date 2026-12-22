# NumPy backpropagation and gradient checking

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[NumPy conventions](../../../docs/implementations/numpy.md)

[Model](model.py) · [Gradient check](gradient_check.py) · [Public API](__init__.py) ·
[Experiment](experiment.py) · [Tests](tests/test_numpy_backpropagation.py)

```bash
python -m pip install -e ".[dev]"
python -m ml_scratch.numpy.backpropagation.experiment
# Equivalent installed command: ml-numpy-backpropagation
python -m pytest topics/07_backpropagation/numpy/tests
```

Samples are rows,
so a layer computes `Z = A W^T + b` for the whole batch. The backward pass handles every sample
at once with three hand-derived products:

```text
dL/dW      = Delta^T A_prev        (the sum of per-sample outer products delta a^T)
dL/db      = Delta summed over rows
Delta_prev = (Delta W) * g'(Z_prev)
```

`Delta` already carries the `1/n` of the mean loss. No autodiff, optimizer, or neural-network
library is involved.

All parameters live in one flat float64 vector, in C++ checkpoint order. Each layer's `W` and `b`
are reshaped views into it, so the vector that the gradient check perturbs is the same storage
the forward pass reads. `set_parameters` copies into that storage in place, and `parameters()`
returns a copy. A generic `deepcopy` would turn the views into independent arrays and silently
detach them, so `__deepcopy__` rebuilds the views over the copy's own storage. A test covers this.

Central differences perturb one coordinate of a copy's flat vector at a time, and every loss
evaluation is a single batched pass. The comparison is vectorized: norms, a first-maximum
`argmax` for the worst entry, and the floored elementwise ratio.

The [configuration](config.py) defines layer types and reproduces the C++ initialization
stream. The [protocol](protocol.py) uses a local `random.Random(seed)` for shuffling.

Overflow in a diverging run is reported as `ArithmeticError` by the epoch-loss check, without
NumPy runtime warnings. Saturated logits use `logaddexp` and max-shifted log-sum-exp.

[Tests](tests/test_numpy_backpropagation.py) check central differences, error orders,
view aliasing, stable losses, checkpoint compatibility, and recorded training results.
