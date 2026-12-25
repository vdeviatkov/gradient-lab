"""Run the shared logistic regression experiment with JAX."""

import ml_scratch.jax.logistic_regression as backend
from ml_scratch.numpy.logistic_regression import experiment as protocol

from ml_scratch.jax import enable_x64


@enable_x64()
def run_experiment(seed=protocol.SEED):
    return protocol.run_with(backend, seed)


def main():
    protocol.main(run_experiment, "JAX")


if __name__ == "__main__":
    main()
