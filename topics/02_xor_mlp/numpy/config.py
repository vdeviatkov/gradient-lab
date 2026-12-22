from dataclasses import dataclass


@dataclass(frozen=True)
class MlpTrainingResult:
    """Describe a completed training attempt without hiding non-convergence."""

    epochs: int
    converged: bool
    loss_per_epoch: tuple[float, ...]


@dataclass(frozen=True)
class MlpParameters:
    """Every learnable value, in a shape that can be read, compared, and set by hand."""

    input_weights: tuple[tuple[float, ...], ...]
    hidden_biases: tuple[float, ...]
    output_weights: tuple[float, ...]
    output_bias: float
