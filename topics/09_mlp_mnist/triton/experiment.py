"""Run the scalar MLP-versus-softmax MNIST protocol with the Triton network and softmax model."""

from ml_scratch.pure.mlp_mnist import experiment as protocol
from ml_scratch.triton.softmax_mnist.model import SoftmaxRegression, byte_images

from .model import ClassificationNetwork


def run_experiment(directory=None, seed=protocol.SEED, **options):
    options.setdefault("checkpoint", protocol.default_checkpoint("triton"))
    return protocol.run_with(
        ClassificationNetwork, SoftmaxRegression, byte_images, directory, seed, **options
    )


def main():
    protocol.main(run_experiment, "Triton", "triton")


if __name__ == "__main__":
    main()
