from dataclasses import dataclass

from .config import ClassificationMetrics, LogisticTrainingResult, ThresholdSelectionResult

SEED = 20260904
TRAINING_DATA = tuple(
    ((x,), 0) for x in (-2.8, -2.4, -2.0, -1.6, -1.2, -0.8, -0.4, 0.0, 0.3, 0.6, 0.9, 1.2)
) + tuple(((x,), 1) for x in (0.4, 1.0, 1.6, 2.2))
VALIDATION_DATA = tuple(((x,), 0) for x in (-1.5, -0.5, 0.2, 0.7, 1.1, 1.5)) + tuple(
    ((x,), 1) for x in (0.5, 0.9, 1.4)
)
TEST_DATA = tuple(((x,), 0) for x in (-2.2, -1.4, -0.7, -0.1, 0.4, 0.8, 1.2, 1.7)) + tuple(
    ((x,), 1) for x in (0.6, 1.5)
)
CANDIDATE_THRESHOLDS = tuple(i / 100 for i in range(15, 76, 5))


@dataclass(frozen=True)
class ExperimentResult:
    training: LogisticTrainingResult
    weights: tuple[float, ...]
    bias: float
    selection: ThresholdSelectionResult
    baseline: ClassificationMetrics
    default: ClassificationMetrics
    selected: ClassificationMetrics
