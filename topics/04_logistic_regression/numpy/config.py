from dataclasses import dataclass


@dataclass(frozen=True)
class ConfusionMatrix:
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    true_positives: int = 0


@dataclass(frozen=True)
class ClassificationMetrics:
    confusion: ConfusionMatrix
    accuracy: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class ThresholdSelectionResult:
    threshold: float
    metrics: ClassificationMetrics


@dataclass(frozen=True)
class LogisticTrainingConfig:
    learning_rate: float = 0.1
    max_epochs: int = 1_000
    batch_size: int = 0  # Zero selects full-batch descent, as in C++.
    shuffle: bool = True
    seed: int = 0
    positive_class_weight: float = 1.0
    target_loss: float = 0.0  # Zero disables early stopping.


@dataclass(frozen=True)
class LogisticTrainingResult:
    epochs: int
    converged: bool
    loss_per_epoch: tuple[float, ...]
