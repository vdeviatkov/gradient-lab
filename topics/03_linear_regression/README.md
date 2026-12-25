# Linear regression

[All topics](../../README.md#topics) · [Idea and mathematics](idea.md) · [Setup](../../docs/getting-started.md)

**Implementations:** [C++](cpp/README.md) · [NumPy](numpy/README.md) · [PyTorch](pytorch/README.md) · [JAX](jax/README.md) · [Backend status](../../README.md#topics)

Four ways to fit the same line — an exact closed-form reference and three gradient methods — in
NumPy, PyTorch, JAX, and C++. The NumPy experiment then goes after the two numbers that decide
whether gradient descent works at all on a least-squares problem: the largest step it tolerates,
and how many steps it needs. Both are properties of the loss Hessian, both are predicted from it,
and both are then measured.

The fitted relationship is `y = 1.5 + 2x` exactly, over nine training and three test examples
small enough to read, with seed `20260903` for the stochastic methods.

## Running it

After [setup](../../docs/getting-started.md), run the NumPy experiment.

```bash
ml-numpy-linear-regression
```

C++:

```bash
cmake -S . -B build
cmake --build build
./build/cpp_linear_regression
```

## Comparing updates with C++

The C++ run recorded on 2026-10-02 with Apple clang 17.0.0 on macOS 26.3.1 (arm64)
took 135 epochs for batch GD, 51 for SGD, and 92 for mini-batch GD on the same line.
C++ differentiates half the mean squared error. NumPy, PyTorch, and JAX differentiate the full
MSE, so their gradients contain a factor of two. To compare one update, halve the NumPy
or PyTorch learning rate and use the same initial parameters and batch. See the
[derivation](idea.md) for the effect of this factor on stability.

## NumPy reproduction

Measured on 2026-10-20 with CPython 3.14.7 and NumPy 2.5.4 on macOS 26.3.1 (arm64).
Command: `python -m ml_scratch.numpy.linear_regression.experiment`.
Reported quantities are measured losses, predictions, and iteration counts from the current run;
no runtime comparison is claimed. See the [NumPy implementation](numpy/README.md) for conventions.

Seed `20260903` uses nine training rows and three test rows for `y = 1.5 + 2x`. The closed form returned weight `2.0`, bias `1.5`, and zero test MSE.
At target training MSE `1e-12`, batch GD (rate `0.10`) took 64 epochs, SGD (rate `0.03`) took 25,
and mini-batch GD (rate `0.05`, size 3) took 44. Test MSEs were respectively `8.866e-13`,
`4.443e-13`, and `9.585e-13`.

The Hessian stability threshold `2/lambda_max` was `0.6`. After 1,000 epochs, rates at 99% and
101% of that threshold gave training MSE `1.888e-17` and `1.057e+18` respectively.
At 90% of each problem's own threshold and target MSE `1e-10`, scaling feature two by 100
raised the condition estimate to `12762.47` and required 99,481 epochs. Standardization reduced
the estimate to `1.13` and required 69 epochs. At scale 1 the raw run took 56 epochs.
The near-collinearity runs used the command's seed; at separation `1e-6` the fitted weights were
approximately `(-310.7939, 315.7940)` with MSE `3.339e-7`, while `1e-8` was refused as singular
to working precision. These diagnostics use synthetic fixtures, not a real-world performance test.

## PyTorch reproduction

Measured on 2026-10-21 using CPython 3.14.7 and PyTorch 2.14.1 on macOS 26.3.1 (arm64),
CPU float64. Command: `python -m ml_scratch.pytorch.linear_regression.experiment` after installing
`.[pytorch]`. See the [PyTorch implementation](pytorch/README.md) for contracts and tests.

Seed `20260903` uses nine-row exact-line training fixture and three held-out test rows
as the NumPy experiment. The closed form returned weight `2.0`, bias `1.5`, and zero test MSE.
Batch GD, SGD, and mini-batch GD took 64, 25, and 44 epochs at their respective rates `0.10`,
`0.03`, and `0.05` (mini-batch size 3), reaching target training MSE `1e-12`. Their test MSEs were
`8.866e-13`, `4.443e-13`, and `9.585e-13`.

The stability threshold `2/lambda_max` was `0.6`; rates at 99% and 101% of it produced MSE
`1.888e-17` and `1.057e+18` after 1,000 epochs. At feature scale 100, the raw condition estimate
was `12762.47`, requiring 99,481 epochs at 90% of the stability threshold to reach MSE `1e-10`.
Standardization reduced those figures to `1.13` and 69 epochs.

At near-collinearity separation `1e-6`, weights were approximately `(-310.8812, 315.8813)` with
MSE `3.339e-7`. The NumPy weights differ slightly on this ill-conditioned normal equation while
both losses agree to the displayed precision; individual coefficients are unstable here.
Separation `1e-8` was refused as singular to working precision. The diagnostic data uses the
command's seed throughout. These are synthetic accuracy/convergence measurements, not timings.

## JAX reproduction

Run `ml-jax-linear-regression` after [JAX setup](../../docs/implementations/jax.md).
Measured on 2026-12-24 with seed `20260903`, JAX 0.12.2, NumPy 2.5.4, and CPython 3.14.7
on macOS 26.3.1 (arm64 CPU, float64).

Batch, stochastic, and mini-batch GD converged in 64, 25, and 44 epochs. At feature scale 100,
standardizing reduced the epoch count from 99,481 to 69.
