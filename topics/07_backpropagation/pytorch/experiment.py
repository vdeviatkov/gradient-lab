"""Run the shared protocol (checks, step-size sweep, spiral training) on the PyTorch backend."""

from ml_scratch.numpy.backpropagation import protocol

from . import gradient_check
from .model import FeedForwardNetwork


def run_experiment(seed=protocol.SEED, epochs=protocol.EPOCHS):
    return protocol.run_with(FeedForwardNetwork, gradient_check, seed, epochs)


def main():
    protocol.main(run_experiment, "PyTorch")


if __name__ == "__main__":
    main()
