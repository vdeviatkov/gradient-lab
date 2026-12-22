"""Fixtures shared by topic-local test suites."""

import random

import pytest

from ml_scratch.mnist import write_idx


@pytest.fixture
def synthetic_mnist(tmp_path):
    """A tiny IDX directory where digit k lights pixel k amid noise; enough for the protocol."""
    side = 4
    rng = random.Random(0)
    for prefix, count in (("train", 120), ("t10k", 40)):
        labels = [index % 10 for index in range(count)]
        images = bytearray()
        for label in labels:
            image = [rng.choice((0, 0, 0, rng.randrange(1, 80))) for _ in range(side * side)]
            image[label] = 255
            images.extend(image)
        write_idx(tmp_path / f"{prefix}-images-idx3-ubyte", (count, side, side), images)
        write_idx(tmp_path / f"{prefix}-labels-idx1-ubyte", (count,), labels)
    return tmp_path
