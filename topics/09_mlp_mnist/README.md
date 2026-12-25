# MLP on MNIST

[All topics](../../README.md#topics) · [Idea and mathematics](idea.md) · [Setup](../../docs/getting-started.md)

**Implementations:** [C++](cpp/README.md) · [NumPy](numpy/README.md) · [PyTorch](pytorch/README.md) · [JAX](jax/README.md) · [Triton](triton/README.md) · [Backend status](../../README.md#topics)

This experiment puts one hidden layer in front of the softmax classifier of
[experiment 08](../08_softmax_mnist/README.md) and measures what that buys, under identical
conditions.

## Getting the data

MNIST is not committed. Download it first:

```bash
./scripts/download_mnist.sh
```

Set `ML_SCRATCH_MNIST_DIR` to read the IDX files from elsewhere. The experiment exits with these
instructions if the data is missing.

## Method

The dataset, preprocessing (pixels rescaled into `[0, 1]`), splits (54000 / 6000 / 10000), batch
size (64), and seed (`20260911`) are all identical to experiment 08. The softmax baseline is
**retrained inside this experiment** rather than quoted, so both numbers come from the same run on
the same machine.

1. Four architectures are each trained for 5 epochs and ranked by validation accuracy: 64 and 128
   hidden units, ReLU and tanh, learning rates 0.10 and 0.50.
2. The winner is trained for 25 epochs. The epoch loop is driven by the experiment rather than
   inside `fit`, so validation accuracy is measured after every epoch and the parameters are
   checkpointed whenever it improves. Each epoch advances the shuffle seed.
3. The best checkpoint is **reloaded from disk**, and the restored model is the one evaluated. The
   save/load round trip is therefore exercised for real, not only in a unit test.
4. The test split is evaluated once, from the restored checkpoint: accuracy, macro F1, per-digit
   F1, and the full confusion matrix, next to the linear model's.

## Running it

```bash
cmake -S . -B build
cmake --build build
./build/cpp_mlp_mnist

# Python backends (after installing the checkout)
python -m ml_scratch.numpy.mlp_mnist.experiment
python -m ml_scratch.pytorch.mlp_mnist.experiment   # needs .[pytorch]
python -m ml_scratch.triton.mlp_mnist.experiment    # Linux + CUDA, needs .[triton]
```

Expect roughly four minutes: 25 epochs at about 5.7 s each, plus the architecture search and the
linear baseline. The checkpoint is written to `data/mlp_mnist_best.checkpoint`, inside the ignored
`data/` directory. The Python backends write `data/mlp_mnist_best.<backend>.checkpoint` in the
same text format, so each language can restore the other's file (`--checkpoint` overrides the
path).

The executable prints only values measured during the current run. It exits unsuccessfully unless
the MLP beats the linear model, the restored checkpoint reproduces the best validation accuracy
exactly, and the training loss decreases over the run.

## Measured result

Recorded on 2026-09-11 with Apple clang 17.0.0 on macOS 26.3.1 (arm64), CMake build type `Release`,
seed `20260911`. Training the selected network took **143.57 s** for 25 epochs, 5.74 s per epoch.

Architecture search (5 epochs each):

| Configuration | Parameters | Train loss | Validation accuracy |
|---|---:|---:|---:|
| 64 ReLU, lr 0.10 | 50890 | 0.1081 | 0.9700 |
| 64 tanh, lr 0.10 | 50890 | 0.1330 | 0.9675 |
| 128 ReLU, lr 0.10 | 101770 | 0.0918 | 0.9735 |
| 128 ReLU, lr 0.50 | 101770 | 0.0292 | **0.9792** |

Final run, 128 ReLU at learning rate 0.50:

| Epoch | Training loss | Validation accuracy |
|---:|---:|---:|
| 1 | 0.1445 | 0.9597 |
| 5 | 0.0399 | 0.9732 |
| 10 | 0.0112 | 0.9797 |
| 15 | 0.0025 | **0.9838** |
| 20 | 0.0012 | 0.9833 |
| 25 | 0.0008 | 0.9825 |

Training loss falls to 0.0008 — the network has essentially memorized the training split — while
validation accuracy peaks at epoch 15 and then drifts down. Training loss stops carrying
information about generalization well before the run ends, which is the whole argument for early
stopping. The checkpoint from epoch 15 was restored and reproduced its `0.9838` validation accuracy
exactly.

Held-out comparison, test split evaluated once:

| Model | Parameters | Test accuracy | Macro F1 |
|---|---:|---:|---:|
| softmax regression | 7850 | 0.9221 | 0.9209 |
| MLP, 128 ReLU | 101770 | **0.9814** | 0.9813 |

The test error rate fell from `0.0779` to `0.0186`, a **76.1% reduction**, for 13x the parameters.

Per-digit F1 rose everywhere, and by far the most for the digits the linear model handled worst:

| Digit | Linear | MLP |
|---:|---:|---:|
| 0 | 0.9662 | 0.9863 |
| 1 | 0.9738 | 0.9903 |
| 2 | 0.9066 | 0.9801 |
| 3 | 0.8961 | 0.9802 |
| 4 | 0.9318 | 0.9811 |
| 5 | 0.8806 | 0.9809 |
| 6 | 0.9457 | 0.9843 |
| 7 | 0.9241 | 0.9775 |
| 8 | 0.8769 | 0.9770 |
| 9 | 0.9070 | 0.9753 |

The spread across digits collapsed from `0.8769`–`0.9738` to `0.9753`–`0.9903`.

The specific confusions that limited the linear model fell much further than the overall error rate:

| Confusion | Linear | MLP | Reduction |
|---|---:|---:|---:|
| 5 predicted as 3 | 53 | 6 | 89% |
| 8 predicted as 3 | 40 | 5 | 88% |
| 7 predicted as 9 | 40 | 9 | 78% |
| 4 predicted as 9 | 41 | 11 | 73% |

Three of the four fell by more than the 76% overall reduction. These are the digit pairs whose ink
overlaps most in raw pixel space — precisely what a per-pixel linear vote cannot separate and what
learned hidden features can. The improvement is not a uniform rescaling of a fixed error pattern;
the hidden layer removed the structure that limited the linear model.

What remains is different in character: the MLP's largest single confusion cells are in the single
digits and spread thinly across many pairs, which is the residual a fully connected model still
carries because it has no built-in notion of locality or translation. That is the argument for the
convolutional milestone.

## NumPy, PyTorch, and Triton reproduction

Measured on 2026-10-29, seed `20260911`, with the experiment commands listed under
[Running it](#running-it):
- **NumPy and PyTorch:** CPython 3.14.7, NumPy 2.5.4, and PyTorch 2.14.1 (CPU
  float64) on macOS 26.3.1 (arm64).
- **Triton:** an NVIDIA GeForce RTX 5080 (driver 615.71.09) under Ubuntu 24.04 with CPython
  3.12.3, PyTorch 2.11.0+cu128, and Triton 3.6.0, in float64.

All three runs met every criterion listed above. They printed **identical output** apart from
wall-clock time, through 25 epochs of non-convex training: the same search table, every
per-epoch loss and validation accuracy, the same checkpointed epoch, and the same confusion
matrices. Each backend reuses its topic 07 network and topic 08 softmax model. They share the
C++ initialization (topic 07 reproduces `std::mt19937` exactly), the pixel scaling, and a local
`random.Random` shuffle stream. C++'s `std::shuffle` is not specified across standard libraries,
so the trajectory differs from the C++ run above.

| Configuration | Parameters | Train loss | Validation accuracy |
|---|---:|---:|---:|
| 64 ReLU, lr 0.10 | 50890 | 0.1145 | 0.9690 |
| 64 tanh, lr 0.10 | 50890 | 0.1334 | 0.9672 |
| 128 ReLU, lr 0.10 | 101770 | 0.0942 | 0.9750 |
| 128 ReLU, lr 0.50 | 101770 | 0.0326 | **0.9810** |

The ranking is the same as C++'s, and so is the selected network: 128 ReLU at learning rate 0.50.

| Epoch | Training loss | Validation accuracy |
|---:|---:|---:|
| 1 | 0.1217 | 0.9668 |
| 5 | 0.0375 | 0.9797 |
| 10 | 0.0188 | 0.9763 |
| 14 | 0.0029 | **0.9833** |
| 15 | 0.0022 | 0.9833 |
| 20 | 0.0011 | 0.9818 |
| 25 | 0.0008 | 0.9818 |

The shape matches C++: training loss falls to 0.0008 while validation accuracy peaks mid-run
(epoch 14 here, 15 in C++) and then drifts down. Epoch 15 tied 0.9833, and the strict-improvement
rule kept epoch 14. The checkpoint from epoch 14 was restored from disk and reproduced 0.9833
exactly.

| Model | Parameters | Test accuracy | Macro F1 |
|---|---:|---:|---:|
| softmax regression, lr 0.50 | 7850 | 0.9191 | 0.9179 |
| MLP, 128 ReLU | 101770 | **0.9805** | 0.9804 |

The test error rate fell from `0.0809` to `0.0195`, a **75.9% reduction** (C++: 76.1%). Per-digit
F1 rose for every digit, most for 5 (0.8676 to 0.9792) and 8 (0.8684 to 0.9784), the two digits
the linear model handled worst. The spread across digits narrowed from 0.8676–0.9712 to
0.9743–0.9904.

The four confusions the driver watches were chosen from the C++ linear run. This linear run made
far fewer of them (5 as 3: 18, 4 as 9: 12, 7 as 9: 25, 8 as 3: 27), so the MLP's counts there
(10, 8, 9, 5) say less. The C++ claim is therefore checked against this run's own worst linear
confusions. These counts come from the same models, but the driver does not print them:

| Confusion | Linear | MLP | Reduction |
|---|---:|---:|---:|
| 9 predicted as 4 | 61 | 7 | 89% |
| 8 predicted as 5 | 59 | 2 | 97% |
| 3 predicted as 5 | 40 | 5 | 88% |
| 2 predicted as 8 | 38 | 10 | 74% |
| 9 predicted as 7 | 27 | 4 | 85% |
| 8 predicted as 3 | 27 | 5 | 81% |

Five of the six fell by more than the 75.9% overall reduction, so the conclusion holds for this
trajectory too: the hidden layer removed the overlapping-ink structure that limited the linear
model. The MLP's 195 test errors spread over 62 off-diagonal cells, and none holds more than 10.

The linear baseline uses the C++ experiment 08 setting, learning rate 0.50, so both protocols
match. It scored 0.9191 here, against 0.9231 for the 0.10 the Python experiment 08 selected and
0.9221 for C++. The comparison is therefore slightly more favorable to the MLP than it would be
against the best linear model.

Wall-clock time for the 25-epoch loop, including each epoch's validation pass and checkpoint
writes, was 6.26 s for NumPy, 14.17 s for PyTorch on the CPU, and
12.70 s for Triton on the GPU. These are recorded as measured, not as a benchmark; see topic 08
for why these backends are not comparable on speed. The checkpoint the C++ run left in `data/`
also loads into the Python networks. Restored in NumPy, it reproduced the recorded C++ test
accuracy of 0.9814.

## JAX reproduction

Run `ml-jax-mlp-mnist` after [JAX setup](../../docs/implementations/jax.md).
Measured on 2026-12-24 with seed `20260911`, JAX 0.12.2, NumPy 2.5.4, and CPython 3.14.7
on macOS 26.3.1 (arm64 CPU, float64).

Validation selected 128 ReLU units and learning rate 0.50. The first best checkpoint was epoch
14 with validation accuracy 0.9833. Restored test accuracy was 0.9805 and macro F1 was 0.9804,
versus 0.9191 accuracy for the fixed linear baseline.
