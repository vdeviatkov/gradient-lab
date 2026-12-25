# XOR multilayer perceptron

[All topics](../../README.md#topics) · [Idea and mathematics](idea.md) · [Setup](../../docs/getting-started.md)

**Implementations:** [C++](cpp/README.md) · [NumPy](numpy/README.md) · [PyTorch](pytorch/README.md) · [JAX](jax/README.md) · [Backend status](../../README.md#topics)

The perceptron milestone ended with a failure it could not fix: XOR is not linearly separable, so
one straight boundary cannot sort its four rows. This milestone adds a hidden layer and shows the
failure go away — and then asks the question the fix invites, which is *how much* hidden layer is
needed. All four backends use `2 → h → 1` with tanh hidden units, one linear output, binary cross-entropy with the sigmoid
applied inside the loss, and full-batch gradient descent on gradients written out from the chain
rule. Full batch rather than stochastic, because the dataset is the complete four-row truth table
— there is nothing to sample, and every epoch sees the same gradient, which makes a run a
deterministic function of its seed.

## Running it

After [setup](../../docs/getting-started.md), run the NumPy experiment.

```bash
ml-numpy-mlp
```

C++:

```bash
cmake -S . -B build
cmake --build build
./build/cpp_xor_mlp
```

The C++ executable runs the headline case only and exits unsuccessfully unless all four
predictions are correct and the loss reaches its threshold.

## C++ result

On 2026-10-02, the C++ run with Apple clang 17.0.0 on macOS 26.3.1 (arm64), seed `7`,
four hidden units, learning rate `0.5`, and target loss `0.02` converged in 376 epochs.
Final BCE was `0.019930`. The probabilities in truth-table order were `0.0046`, `0.9799`,
`0.9771`, and `0.0311`.

C++ and NumPy draw Glorot-scaled weights from different random streams. Equal seeds can
therefore lead to different starting points and epoch counts.

## NumPy reproduction

Measured on 2026-10-20 with CPython 3.14.7 and NumPy 2.5.4 on macOS 26.3.1 (arm64).
Command: `python -m ml_scratch.numpy.mlp.experiment`.
Reported quantities are measured losses, predictions, and iteration counts from the current run;
no runtime comparison is claimed. See the [NumPy implementation](numpy/README.md) for conventions.

At headline seed `7`, four hidden units, learning rate `0.5`, target BCE `0.02`, and a
10,000-epoch budget, XOR converged in 344 epochs with BCE `0.019932` and accuracy `1.0000`.
The maximum absolute gradient disagreement against central differences (epsilon `1e-5`) was
`1.053e-11` before training. The full XOR truth table is used throughout.

The default width sweep used seeds `0..9`, with the same rate, target, and budget:

| Hidden units | Solved | Median epochs among solved runs |
|---:|---:|---:|
| 1 | 0/10 | — |
| 2 | 9/10 | 453.0 |
| 3 | 10/10 | 360.5 |
| 4 | 10/10 | 342.5 |
| 8 | 10/10 | 283.5 |

These are measured initialization outcomes on a complete truth table, not a generalization
estimate or a guarantee across all seeds.

## PyTorch reproduction

Measured on 2026-10-21 using CPython 3.14.7 and PyTorch 2.14.1 on macOS 26.3.1 (arm64),
CPU float64. Command: `python -m ml_scratch.pytorch.mlp.experiment` after installing
`.[pytorch]`. See the [PyTorch implementation](pytorch/README.md) for contracts and tests.

The four-unit headline network at seed `7`, rate `0.5`, target BCE `0.02`, and 10,000-epoch
budget solved the complete XOR truth table in 344 epochs, with BCE `0.019932` and accuracy
`1.0000`. Before training, maximum absolute manual/central-difference gradient error was
`1.061e-11` at epsilon `1e-5`; tests independently compare the manual gradients with autograd.

The default width sweep over seeds `0..9` matched the NumPy outcomes: widths 1, 2, 3, 4, and 8
solved `0/10`, `9/10`, `10/10`, `10/10`, and `10/10` trials. Median epochs among solved trials
were respectively undefined, `453.0`, `360.5`, `342.5`, and `283.5`. These are initialization
sensitivity measurements on the whole truth table.

## JAX reproduction

Run `ml-jax-mlp` after [JAX setup](../../docs/implementations/jax.md).
Measured on 2026-12-24 with seed `7`, JAX 0.12.2, NumPy 2.5.4, and CPython 3.14.7
on macOS 26.3.1 (arm64 CPU, float64).

The four-unit network solved XOR in 344 epochs with BCE 0.019932. Over seeds 0–9, widths 1, 2,
3, 4, and 8 solved 0, 9, 10, 10, and 10 trials respectively.
