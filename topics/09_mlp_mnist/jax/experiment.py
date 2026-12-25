"""Run the shared MLP-versus-softmax MNIST protocol with the JAX network and softmax model."""

from ml_scratch.jax.softmax_mnist.model import SoftmaxRegression, byte_images
from ml_scratch.numpy.mlp_mnist import protocol

from ml_scratch.jax import enable_x64

from .model import ClassificationNetwork


@enable_x64()
def run_experiment(directory=None, seed=protocol.SEED, **options):
    options.setdefault("checkpoint", protocol.default_checkpoint("jax"))
    return protocol.run_with(
        ClassificationNetwork, SoftmaxRegression, byte_images, directory, seed, **options
    )


def main():
    protocol.main(run_experiment, "JAX", "jax")


if __name__ == "__main__":
    main()
