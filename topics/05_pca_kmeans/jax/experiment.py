"""Run the shared pca kmeans experiment with JAX."""

import ml_scratch.jax.pca_kmeans as backend
from ml_scratch.numpy.pca_kmeans import experiment as protocol

from ml_scratch.jax import enable_x64


@enable_x64()
def run_experiment(seed=protocol.SEED):
    return protocol.run_with(backend, seed)


def main():
    protocol.main(run_experiment, "JAX")


if __name__ == "__main__":
    main()
