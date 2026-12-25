"""Run the shared mlp experiment with JAX."""

import ml_scratch.jax.mlp as backend
from ml_scratch.numpy.mlp import experiment as protocol

from ml_scratch.jax import enable_x64

gradient_check = protocol.gradient_check


@enable_x64()
def run_experiment(seed=7, seeds=10):
    return protocol.run_with(backend, seed, seeds)


def main():
    protocol.main(run_experiment, "JAX")


if __name__ == "__main__":
    main()
