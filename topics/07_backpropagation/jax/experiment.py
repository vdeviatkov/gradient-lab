"""Run the shared protocol (checks, step-size sweep, spiral training) on the JAX backend."""

from ml_scratch.numpy.backpropagation import protocol

from ml_scratch.jax import enable_x64

from . import gradient_check
from .model import FeedForwardNetwork


@enable_x64()
def run_experiment(seed=protocol.SEED, epochs=protocol.EPOCHS):
    return protocol.run_with(FeedForwardNetwork, gradient_check, seed, epochs)


def main():
    protocol.main(run_experiment, "JAX")


if __name__ == "__main__":
    main()
