# Pure-Python MLP on MNIST

[Topic and measured results](../README.md) · [Mathematics](../idea.md) ·
[Python conventions](../../../docs/implementations/pure-python.md)

[Model](model.py) · [Public API](__init__.py) · [Experiment](experiment.py) ·
[Tests](tests/test_mlp_mnist.py)

```bash
python -m pip install -e ".[dev]"
./scripts/download_mnist.sh                     # data/ is not committed
python -m ml_scratch.pure.mlp_mnist.experiment  # about 45 minutes
# Equivalent installed command: ml-mlp-mnist
python -m pytest topics/09_mlp_mnist/python/tests
```

As in C++, this topic applies existing models rather than defining new ones. The network is the
[topic 07 network](../../07_backpropagation/python/README.md), and the baseline is the
[topic 08 softmax regression](../../08_softmax_mnist/python/README.md). The [model](model.py)
adds `ClassificationNetwork`, a subclass that plays the role of the C++ class-index overloads.
Architecture, initialization, the flat parameter layout, single-sample passes, and checkpoints
are inherited. `loss`, `accuracy`, `gradient`, and `fit` take class labels instead of one-hot
targets, and `predictions` and `confusion_matrix` are added. Tests require every one of them to
match the topic 07 methods on the equivalent one-hot targets, through a whole training run.

**What the subclass changes is speed.** The inherited per-sample backward pass loops over every
first-layer weight in Python. At 100,352 weights per image, that would take hours per epoch. The
subclass computes the same chain rule in a different order:
- **Sparse first layer.** It reads topic 08's `SparseDataset`: a zero pixel contributes nothing to
  any pre-activation or weight gradient, and about 81% of MNIST pixels are zero. Pre-activations
  gather only the nonzero inputs' weights with `operator.itemgetter`, and sum in C with
  `sum(map(mul, ...))`.
- **Feature-major gradient.** The first-layer gradient is kept as one column of hidden-unit deltas
  per input that was nonzero somewhere in the batch, `column_i += x_i * delta`, so each update is
  a C-level `map` over 128 values. Weights of inputs that were zero across the whole batch have a
  zero gradient and are not touched.
- **Batched later layers.** Their gradients are summed outer products, `delta^T A`, computed once
  per batch as dot products over the batch.

The result is exact up to floating-point summation order. Training takes about 1.1 ms per image,
and the full experiment about 45 minutes.

The [experiment](experiment.py) runs the C++ protocol:
1. Four architectures train for 5 epochs each, and validation accuracy picks one.
2. The winner trains for 25 single-epoch `fit` calls with shuffle seeds `seed + epoch`. It is
   checkpointed to disk whenever validation accuracy strictly improves.
3. The checkpoint is restored with `ClassificationNetwork.load`, and the restored network is the
   one evaluated on the test split, once.
4. The softmax baseline is retrained with the C++ experiment 08 setting, learning rate 0.50 for
   30 epochs.

`run_with` takes a backend's network class, softmax class, and dataset builder, so the NumPy,
PyTorch, and Triton experiments run this protocol unchanged. Checkpoints use the
[topic 07 format](../../07_backpropagation/python/checkpoint.py), which is the C++ text format.

[Model tests](tests/test_mlp_mnist.py) cover:
- agreement with the topic 07 network on one-hot targets, for one, two, and three layers and
  every activation;
- sparse-versus-dense exactness, and untouched weights for all-zero batches;
- learning, reproducibility, `target_loss`, the confusion matrix, checkpoints, divergence, and
  invalid input.

[Experiment tests](tests/test_mlp_mnist_experiment.py) run the whole protocol on a generated IDX
directory, including the checkpoint restore. When MNIST is present, they also run it on a
2000-image subset. When the C++ experiment's checkpoint is present, they restore it and check
that the values re-save byte-identically.
