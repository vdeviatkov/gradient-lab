from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingResult:
    """Describe a completed training attempt without hiding non-convergence."""

    epochs: int
    converged: bool
    mistakes_per_epoch: tuple[int, ...]
