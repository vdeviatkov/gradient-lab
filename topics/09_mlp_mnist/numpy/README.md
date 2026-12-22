# NumPy MLP on MNIST

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[NumPy conventions](../../../docs/implementations/numpy.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_numpy_mlp_mnist.py)

```bash
python -m pip install -e ".[dev]"
python -m ml_scratch.numpy.mlp_mnist.experiment
# Equivalent installed command: ml-numpy-mlp-mnist
python -m pytest topics/09_mlp_mnist/numpy/tests
```

`ClassificationNetwork` subclasses the [topic 07 NumPy network](../../07_backpropagation/numpy/README.md)
and adds the class-index methods: `loss`, `accuracy`, `predictions`, `confusion_matrix`,
`gradient`, and `fit`. The math is not re-derived. Each batch's labels become one-hot rows, and
the inherited `_gradient` runs the batched backward pass: `G_l = Delta_l^T A_(l-1)` and
`Delta_(l-1) = (Delta_l W_l) * g'(Z_(l-1))`.

Data is topic 08's `ByteImageDataset`, so images stay `uint8` and are scaled by `1/255` per batch.
Full-split loss, predictions, and gradients run in 4096-row chunks, which bounds every layer's
activation buffer. The softmax baseline is the
[topic 08 NumPy model](../../08_softmax_mnist/numpy/README.md), and checkpoints are the shared C++
text format.

The [experiment protocol](protocol.py) shares splits and selection rules across backends.
Tests compare byte and dense examples, verify chunked evaluation, and run the protocol
on synthetic IDX files. With MNIST installed, they also check the recorded full run.
