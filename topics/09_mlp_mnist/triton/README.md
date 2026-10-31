# Triton MLP on MNIST

[Topic and results](../README.md) · [Mathematics](../idea.md) ·
[Triton conventions](../../../docs/implementations/triton.md)

[Kernels](kernels.py) · [Model](model.py) · [Public API](__init__.py) ·
[Experiment](experiment.py) · [Tests](tests/test_triton_mlp_mnist.py)

```bash
# Linux with a CUDA GPU (Triton ships Linux wheels only)
python -m pip install -e ".[dev,numpy,triton]"
python -m ml_scratch.triton.mlp_mnist.experiment
# Equivalent installed command: ml-triton-mlp-mnist
python -m pytest topics/09_mlp_mnist/triton/tests

# Linux without a GPU: the same kernels on Triton's CPU interpreter (used by CI)
TRITON_INTERPRET=1 python -m pytest topics/09_mlp_mnist/triton/tests
```

A hidden layer needs only two new kernels; the rest is
[topic 08's](../../08_softmax_mnist/triton/README.md). One training step for a network of any
depth works like this:

1. **`dense_rows`** (new) runs for each hidden layer. The first layer gathers the shuffled batch
   through its index array and scales `uint8` pixels in registers. Each program computes one
   (16 rows, 16 units) tile of `g(X W^T + b)` over 32-input tiles. Only the activation is stored,
   because every derivative below is written through it.
2. **`softmax_rows`** (topic 08) runs the output layer on the last hidden activations and writes
   `p - y`, the loss, and the prediction. The kernel reads labels through the same indices as its
   inputs, so the batch's labels are gathered into `0..B-1` order first.
3. **`hidden_delta`** (new) walks down the network: `delta_prev = (delta W) * g'(a)`. Every delta
   is computed before any update, because each one needs the weights the forward pass used.
4. **`reduce_and_update`** (topic 08) runs once per layer. Each program owns one (16 units,
   32 inputs) weight tile. It sums `delta^T X` over the batch and applies the SGD step in place.
   There are no atomics, and the reduction order is fixed, so training is bit-reproducible. A
   test runs it twice and requires identical parameters.

`gradient()` runs the same kernels with the update switched off. Evaluation runs only the forward
kernels, in 8192-row passes. Parameters live in one flat float64 device tensor in the topic 07
layout, with the topic 07 initialization, so checkpoints are interchangeable with every other
backend and with C++.

**tanh is computed in-kernel from `exp` and `log`.** `libdevice.tanh` compiles for the GPU, but
`TRITON_INTERPRET=1` cannot run it, and CI uses the interpreter. The kernel uses
`tanh|z| = -m / (2 + m)` with `m = expm1(-2|z|)`. `expm1` cancels catastrophically for small `|z|`
if computed as `exp(u) - 1`, so it uses Kahan's form `(exp(u) - 1) u / log(exp(u))`, which divides
the rounding error back out. Measured against NumPy over 200,000 points from 1e-300 to ±1000, the
largest error was 2.3 ulps, on both the GPU and the interpreter. Activations are compile-time
codes in the C++ enum order, and they must be `tl.constexpr` globals for a kernel to read them.

On an RTX 5080, the [experiment](experiment.py) printed the scalar output exactly, apart from
wall-clock time. The model is float64 and launches five small kernels per 64-image batch,
so its timing says nothing about a float32 production kernel. No speedup is claimed.

[Tests](tests/test_triton_mlp_mnist.py) skip unless Triton is installed and either a CUDA device
or `TRITON_INTERPRET=1` is present. They cover:
- trajectories, gradients, predictions, and confusion matrices against the scalar network, for
  zero, one, and two hidden layers. These include 40 hidden units over three tiles, 17 classes
  padded to a 32-wide tile, sigmoid and tanh, and a partial final batch.
- byte and float inputs, bit-reproducibility, chunked evaluation, shared checkpoints, divergence,
  and invalid input;
- with MNIST, a subset protocol against the scalar experiment. On a GPU only, the full
  experiment's recorded results.

All tests pass on the GPU. Under the interpreter, every test passes except the full experiment,
which is skipped there.
