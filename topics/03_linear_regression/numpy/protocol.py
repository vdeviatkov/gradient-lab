import random

Features = tuple[float, ...]
RegressionSample = tuple[Features, float]
RegressionDataset = tuple[RegressionSample, ...]


TRAIN: RegressionDataset = tuple(
    ((x,), 1.5 + 2.0 * x) for x in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
)
TEST: RegressionDataset = (((-2.5,), -3.5), ((0.25,), 2.0), ((3.0,), 7.5))
SEED = 20260903

# A two-feature problem whose second feature is multiplied by a growing scale, which is the
# cheapest way to make a well-posed problem badly conditioned without changing what it means.
_SCALING_BASE = (
    (-2.0, -1.0),
    (-1.5, 0.5),
    (-1.0, 1.0),
    (-0.5, -0.5),
    (0.0, 2.0),
    (0.5, 0.0),
    (1.0, -2.0),
    (1.5, 1.5),
    (2.0, 0.5),
)


def scaled_dataset(scale: float) -> RegressionDataset:
    """Return ``y = 1.5 + 2 a - 0.5 b`` with the second feature measured in units of ``scale``."""
    return tuple(
        ((first, second * scale), 1.5 + 2.0 * first - 0.5 * (second * scale))
        for first, second in _SCALING_BASE
    )


def collinear_dataset(separation: float, *, seed: int = 0, count: int = 12) -> RegressionDataset:
    """Return a dataset whose two features differ by ``separation``, with a little target noise."""
    generator = random.Random(seed)
    rows = []
    for _ in range(count):
        first = generator.uniform(-1.0, 1.0)
        second = first + separation * generator.uniform(-1.0, 1.0)
        target = 1.0 + 2.0 * first + 3.0 * second + 1e-3 * generator.uniform(-1.0, 1.0)
        rows.append(((first, second), target))
    return tuple(rows)
