from dataclasses import dataclass

from ml_scratch.deterministic_random import SplitMix64

SEED = 20260908


@dataclass(frozen=True)
class Split:
    features: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class Dataset:
    train: Split
    validation: Split
    test: Split


def build_dataset(seed=SEED):
    rng = SplitMix64(seed)
    splits = [([], []) for _ in range(3)]
    for label in range(2):
        for index in range(300):
            center = 2.2 * label
            row = (
                center + 1.2 * rng.gaussian(),
                center + 1.2 * rng.gaussian(),
                rng.gaussian(),
                rng.gaussian(),
                rng.gaussian(),
            )
            observed = 1 - label if rng.uniform() < 0.08 else label
            features, labels = splits[0 if index < 150 else 1 if index < 225 else 2]
            features.append(row)
            labels.append(observed)
    return Dataset(*(Split(tuple(x), tuple(y)) for x, y in splits))
