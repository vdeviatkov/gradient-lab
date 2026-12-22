"""Run the shared MNIST protocol (validation search, retraining, one test evaluation) on NumPy."""

from . import protocol
from .model import SoftmaxRegression, byte_images


def run_experiment(directory=None, seed=protocol.SEED, **options):
    return protocol.run_with(SoftmaxRegression, byte_images, directory, seed, **options)


def main():
    protocol.main(run_experiment, "NumPy")


if __name__ == "__main__":
    main()
