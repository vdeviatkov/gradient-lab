import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionTreeConfig:
    criterion: str = "gini"
    max_depth: int = 0  # Zero means unlimited, matching C++.
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    min_impurity_decrease: float = 0.0

    def __post_init__(self):
        if self.criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be gini or entropy")
        for name, minimum in (("max_depth", 0), ("min_samples_split", 2), ("min_samples_leaf", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not math.isfinite(self.min_impurity_decrease) or self.min_impurity_decrease < 0:
            raise ValueError("min_impurity_decrease must be finite and non-negative")
