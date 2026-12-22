import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SoftmaxTrainingConfig:
    learning_rate: float = 0.1
    max_epochs: int = 20
    # Zero means one full-dataset batch per epoch.
    batch_size: int = 64
    shuffle: bool = True
    seed: int = 0
    # Applied to the weights only, never to the biases.
    l2_regularization: float = 0.0
    target_loss: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if type(self.max_epochs) is not int or self.max_epochs <= 0:
            raise ValueError("max_epochs must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 0:
            raise ValueError("batch_size must be a non-negative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a uint32 integer")
        validate_non_negative(self.l2_regularization, "l2_regularization")
        validate_non_negative(self.target_loss, "target_loss")


@dataclass(frozen=True)
class SoftmaxTrainingResult:
    epochs: int
    converged: bool
    # Full-dataset objective (cross-entropy plus penalty) after each epoch's updates.
    loss_per_epoch: tuple[float, ...]


def validate_non_negative(value, name):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
