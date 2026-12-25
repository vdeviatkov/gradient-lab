# Getting started

[Documentation](README.md) · [All experiments](../README.md#topics)

Run commands from the repository root unless a topic README says otherwise.

## Python

Python 3.11 or newer is required. The base install includes NumPy for topics 01–09.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m ml_scratch.numpy.perceptron.experiment
python -m ml_scratch.numpy.mlp.experiment
python -m ml_scratch.numpy.linear_regression.experiment
python -m ml_scratch.numpy.logistic_regression.experiment
```

See [NumPy conventions](implementations/numpy.md) for model imports and experiment commands.
Use `--help` to inspect each command. Install `.[jax]` for [JAX](implementations/jax.md), `.[pytorch]` for
[PyTorch](implementations/pytorch.md), or `.[dev,jax,pytorch]` for the complete CPU test suite. Plotting is available with `.[plotting]`.
Triton kernels (topics 08 and 09) need Linux and a CUDA GPU, or run on Triton's
CPU interpreter; see [Triton conventions](implementations/triton.md).
Check [implementation status](../README.md#topics) for other backends.

## C++

Requires CMake 3.20 or newer, a compiler supporting C++20, and LAPACK, which topic 05's PCA uses for
its eigendecomposition. macOS provides it in the Accelerate framework. On Debian or Ubuntu, install
it with `sudo apt-get install liblapack-dev`. No other third-party library is required.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/cpp_perceptron_logic_gates
./build/cpp_logistic_regression
```

For a multi-configuration generator, add `--config Release` to the build command and
`--build-config Release` to CTest; executable locations follow the generator’s configuration
layout. See the [C++ guide](implementations/cpp.md) for library boundaries and source locations.

## Datasets

Small introductory experiments and every automated test run without downloading a dataset.
The MNIST, CIFAR-10, and character-model experiments require local data:

| Dataset | Download command | Used by |
|---|---|---|
| MNIST | `./scripts/download_mnist.sh` | Topics 08, 09, 12, 13, 14 |
| CIFAR-10 | `./scripts/download_cifar10.sh` | Topic 13 |
| Tiny Shakespeare | `./scripts/download_tiny_shakespeare.sh` | Topics 15–17 |

The scripts write under ignored `data/` directories. Each topic documents its path overrides and
configuration; see the [script reference](../scripts/README.md). Checkpoints, generated figures,
and benchmark output stay local. Follow the [results policy](../results/README.md) when publishing
measurements.

## Verify the checkout

Follow [testing and quality checks](testing.md). The Python and C++ suites use deterministic,
small fixtures and do not require GPUs or downloaded data.
