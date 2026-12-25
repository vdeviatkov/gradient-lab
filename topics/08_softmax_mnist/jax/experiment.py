"""Run the shared MNIST protocol (validation search, retraining, one test evaluation) on JAX."""

from ml_scratch.numpy.softmax_mnist import protocol

from ml_scratch.jax import enable_x64

from .model import SoftmaxRegression, byte_images


@enable_x64()
def run_experiment(directory=None, seed=protocol.SEED, **options):
    return protocol.run_with(SoftmaxRegression, byte_images, directory, seed, **options)


def main():
    protocol.main(run_experiment, "JAX")


if __name__ == "__main__":
    main()
