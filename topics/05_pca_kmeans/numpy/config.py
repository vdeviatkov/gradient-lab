from dataclasses import dataclass
from enum import Enum


class KMeansInitialization(Enum):
    RANDOM_SAMPLES = "random_samples"
    KMEANS_PLUS_PLUS = "kmeans_plus_plus"


@dataclass(frozen=True)
class KMeansConfig:
    initialization: KMeansInitialization = KMeansInitialization.KMEANS_PLUS_PLUS
    max_iterations: int = 300
    restarts: int = 10
    tolerance: float = 1e-12
    seed: int = 0


@dataclass(frozen=True)
class KMeansRestartSummary:
    seed: int
    inertia: float
    iterations: int
    converged: bool
    inertia_per_iteration: tuple[float, ...]


@dataclass(frozen=True)
class KMeansTrainingResult:
    inertia: float
    iterations: int
    converged: bool
    best_restart: int
    restarts: tuple[KMeansRestartSummary, ...]
