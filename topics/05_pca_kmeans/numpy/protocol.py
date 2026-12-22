import math
from collections.abc import Sequence
from dataclasses import dataclass

from ml_scratch.deterministic_random import SplitMix64

SEED = 20260907


@dataclass(frozen=True)
class LabeledSplit:
    features: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class Dataset:
    train: LabeledSplit
    validation: LabeledSplit
    test: LabeledSplit


def build_dataset(seed: int = SEED) -> Dataset:
    rng = SplitMix64(seed)
    splits = [([], []) for _ in range(3)]
    for group, (center_x, center_y) in enumerate(((0.0, 0.0), (6.0, 0.5), (3.0, 5.0))):
        for index in range(40):
            x = center_x + 0.6 * rng.gaussian()
            y = center_y + 0.6 * rng.gaussian()
            row = (
                x + 0.05 * rng.gaussian(),
                y + 0.05 * rng.gaussian(),
                0.8 * x - 0.6 * y + 0.05 * rng.gaussian(),
                0.3 * x + 0.4 * y + 0.05 * rng.gaussian(),
            )
            features, labels = splits[0 if index < 24 else 1 if index < 32 else 2]
            features.append(row)
            labels.append(group)
    return Dataset(*(LabeledSplit(tuple(features), tuple(labels)) for features, labels in splits))


def select_cluster_count(validation_inertia: Sequence[float]) -> int:
    if len(validation_inertia) < 3 or any(
        not math.isfinite(x) or x < 0 for x in validation_inertia
    ):
        raise ValueError("elbow selection needs at least three finite non-negative inertias")
    # range index j represents k=j+1; first maximum gives the lower k on ties.
    return (
        max(
            range(1, len(validation_inertia) - 1),
            key=lambda j: (
                validation_inertia[j - 1] - 2 * validation_inertia[j] + validation_inertia[j + 1]
            ),
        )
        + 1
    )


@dataclass(frozen=True)
class ClusteringReport:
    train_inertia: float
    test_inertia: float
    test_purity: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class ExperimentResult:
    explained_variance: tuple[float, ...]
    variance_ratio: tuple[float, ...]
    reconstruction_errors: tuple[float, ...]
    validation_inertia: tuple[float, ...]
    selected_clusters: int
    baseline: ClusteringReport
    raw: ClusteringReport
    random_initialization: ClusteringReport
    projected: ClusteringReport
