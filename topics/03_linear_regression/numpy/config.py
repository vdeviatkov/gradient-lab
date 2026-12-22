from dataclasses import dataclass
from enum import Enum


class Optimizer(Enum):
    """Which gradient method ``LinearRegression.fit`` runs.

    They differ only in how many examples one parameter update is computed from: all of them,
    one, or a configurable few. That single choice decides how many updates an epoch makes, how
    noisy each one is, and therefore what learning rate is usable.
    """

    BATCH = "batch"
    STOCHASTIC = "stochastic"
    MINI_BATCH = "mini-batch"


@dataclass(frozen=True)
class TrainingConfig:
    """Everything a gradient run needs, so a run is reproducible from this object alone."""

    optimizer: Optimizer = Optimizer.BATCH
    learning_rate: float = 0.01
    max_epochs: int = 1_000
    batch_size: int = 4
    shuffle: bool = True
    seed: int = 0
    target_mse: float = 0.0


@dataclass(frozen=True)
class TrainingResult:
    """Describe a completed run without hiding non-convergence or divergence."""

    epochs: int
    converged: bool
    mse_per_epoch: tuple[float, ...]
    diverged: bool = False
