"""Run the shared perceptron experiment with JAX."""

import ml_scratch.jax.perceptron as backend
from ml_scratch.numpy.perceptron import experiment as protocol

from ml_scratch.jax import enable_x64


@enable_x64()
def run_experiment(seed=7, max_epochs=100):
    return protocol.run_with(backend, seed, max_epochs)


def main():
    protocol.main(run_experiment, "JAX")


if __name__ == "__main__":
    main()
