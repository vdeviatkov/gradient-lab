# The imports below follow the skip guard on purpose: Triton exists only on Linux.
# ruff: noqa: E402
import os
import random

import pytest

pytest.importorskip("triton", reason="Triton is not installed (Linux only)")
torch = pytest.importorskip("torch")
if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("needs a CUDA device or TRITON_INTERPRET=1", allow_module_level=True)

from ml_scratch.numpy.mlp_mnist import ClassificationNetwork as NumpyNetwork
from ml_scratch.numpy.mlp_mnist.experiment import run_experiment as numpy_experiment
from ml_scratch.numpy.softmax_mnist.model import byte_images as numpy_images
from ml_scratch.triton.mlp_mnist import (
    Activation,
    ClassificationNetwork,
    DenseLayer,
    Loss,
    NetworkTrainingConfig,
    byte_images,
)
from ml_scratch.triton.mlp_mnist import model as triton_model
from ml_scratch.triton.mlp_mnist.experiment import run_experiment

from ml_scratch.mnist import FILES, mnist_directory

HAS_MNIST = all((mnist_directory() / name).is_file() for name in FILES)
FULL_RUN = os.environ.get("TRITON_INTERPRET") != "1"  # The interpreter is far too slow for it.
ID, S, T, R = Activation.IDENTITY, Activation.SIGMOID, Activation.TANH, Activation.RELU
SOFTMAX = Loss.SOFTMAX_CROSS_ENTROPY
# Odd widths exercise every mask; 17 classes pad to a 32-wide softmax tile, and 40 hidden units
# span three 16-unit tiles.
ARCHITECTURES = {
    "softmax only": (DenseLayer(23, 4),),
    "one ReLU layer": (DenseLayer(23, 40, R), DenseLayer(40, 4)),
    "tanh then sigmoid": (DenseLayer(23, 6, T), DenseLayer(6, 19, S), DenseLayer(19, 17)),
}


def close(actual, expected, rtol=0.0, atol=0.0):
    torch.testing.assert_close(
        torch.as_tensor(actual, dtype=torch.float64).cpu(),
        torch.as_tensor(expected, dtype=torch.float64),
        rtol=rtol,
        atol=atol,
    )


def byte_problem(count=150, width=23, classes=4, seed=2):
    """Random byte images where class k brightens feature k; odd sizes exercise every edge."""
    rng = random.Random(seed)
    labels = [rng.randrange(classes) for _ in range(count)]
    images = []
    for label in labels:
        image = [rng.choice((0, 0, rng.randrange(256))) for _ in range(width)]
        image[label] = 255
        images.append(bytes(image))
    return images, labels


@pytest.mark.parametrize("layers", ARCHITECTURES.values(), ids=ARCHITECTURES.keys())
def test_kernels_match_the_numpy_network(layers):
    classes = layers[-1].output_size
    images, labels = byte_problem(classes=classes)
    data, numpy_data = byte_images(images, labels, 23), numpy_images(images, labels, 23)
    network, numpy = ClassificationNetwork(layers, SOFTMAX, 6), NumpyNetwork(layers, SOFTMAX, 6)
    close(network.parameters(), numpy.parameters())
    close(network.gradient(data), numpy.gradient(numpy_data), rtol=1e-12, atol=1e-16)
    # 150 rows in batches of 16 end with a partial batch of 6.
    config = NetworkTrainingConfig(learning_rate=0.5, max_epochs=3, batch_size=16, seed=7)
    result, reference = network.fit(data, config), numpy.fit(numpy_data, config)
    close(result.loss_per_epoch, reference.loss_per_epoch, rtol=1e-12)
    close(network.parameters(), numpy.parameters(), rtol=1e-11, atol=1e-14)
    assert network.predictions(data).tolist() == numpy.predictions(numpy_data).tolist()
    assert network.confusion_matrix(data).tolist() == numpy.confusion_matrix(numpy_data).tolist()
    assert network.accuracy(data) == numpy.accuracy(numpy_data)


def test_byte_and_float_inputs_chunks_and_bit_reproducibility(monkeypatch):
    images, labels = byte_problem(count=60)
    data = byte_images(images, labels, 23)
    examples = [([b / 255.0 for b in image], label) for image, label in zip(images, labels)]
    layers = ARCHITECTURES["one ReLU layer"]
    config = NetworkTrainingConfig(learning_rate=0.3, max_epochs=2, batch_size=8, seed=1)
    first, second = (
        ClassificationNetwork(layers, SOFTMAX, 3),
        ClassificationNetwork(layers, SOFTMAX, 3),
    )
    assert first.fit(data, config) == second.fit(examples, config)
    assert torch.equal(first.parameters(), second.parameters())
    third = ClassificationNetwork(layers, SOFTMAX, 3)
    third.fit(data, config)
    assert torch.equal(first.parameters(), third.parameters())
    whole = (first.loss(data), first.predictions(data))
    monkeypatch.setattr(triton_model, "CHUNK", 7)
    assert first.loss(data) == pytest.approx(whole[0], rel=1e-14)
    assert torch.equal(first.predictions(data), whole[1])


def test_checkpoints_are_shared_with_the_numpy_network(tmp_path):
    images, labels = byte_problem(count=40)
    data = byte_images(images, labels, 23)
    network = ClassificationNetwork(ARCHITECTURES["tanh then sigmoid"], SOFTMAX, 8)
    network.fit(data, NetworkTrainingConfig(learning_rate=0.3, max_epochs=2, batch_size=8))
    path = tmp_path / "mlp.checkpoint"
    network.save(path)
    restored = ClassificationNetwork.load(path)
    assert type(restored) is ClassificationNetwork
    assert torch.equal(restored.parameters(), network.parameters())
    assert NumpyNetwork.load(path).parameters().tolist() == network.parameters().tolist()


def test_divergence_and_invalid_input():
    images, labels = byte_problem(count=20)
    data = byte_images(images, labels, 23)
    network = ClassificationNetwork(ARCHITECTURES["one ReLU layer"], SOFTMAX, 2)
    with pytest.raises(ArithmeticError):
        network.fit(data, NetworkTrainingConfig(learning_rate=1e300, max_epochs=3))
    for build in (
        lambda: ClassificationNetwork(ARCHITECTURES["one ReLU layer"], Loss.MEAN_SQUARED_ERROR),
        lambda: ClassificationNetwork((DenseLayer(2, 129),), SOFTMAX),
    ):
        with pytest.raises(ValueError):
            build()
    for dataset in ([], [([0.0] * 23, 4)], [([0.0] * 22, 1)], byte_images([bytes(5)], [0], 5)):
        with pytest.raises(ValueError):
            network.loss(dataset)


@pytest.mark.skipif(not HAS_MNIST, reason="MNIST is not downloaded; see scripts/download_mnist.sh")
def test_real_mnist_subset_matches_the_numpy_protocol(tmp_path):
    options = {
        "max_samples": 600,
        "search_epochs": 1,
        "final_epochs": 2,
        "linear_epochs": 1,
        "validation_size": 200,
        "check": False,
    }
    result = run_experiment(checkpoint=tmp_path / "triton.checkpoint", **options)
    reference = numpy_experiment(checkpoint=tmp_path / "numpy.checkpoint", **options)
    for ours, theirs in zip(result.candidates, reference.candidates, strict=True):
        assert ours.validation_accuracy == theirs.validation_accuracy
        assert ours.final_loss == pytest.approx(theirs.final_loss, rel=1e-11)
    close(result.loss_per_epoch, reference.loss_per_epoch, rtol=1e-11)
    assert result.validation_per_epoch == reference.validation_per_epoch
    assert result.mlp_confusion == reference.mlp_confusion
    assert result.linear_confusion == reference.linear_confusion


@pytest.mark.skipif(
    not (HAS_MNIST and FULL_RUN), reason="needs MNIST and a GPU, not the interpreter"
)
def test_full_mnist_experiment_reproduces_the_recorded_run(tmp_path):
    result = run_experiment(checkpoint=tmp_path / "best.checkpoint")  # Enforces the criteria.
    # Recorded on 2026-10-29 with seed 20260911; every Python backend printed the same values.
    assert result.selected.name == "128 ReLU, lr 0.50"
    assert [round(c.validation_accuracy, 4) for c in result.candidates] == [
        0.9690,
        0.9672,
        0.9750,
        0.9810,
    ]
    assert result.best_epoch == 14 and round(result.best_validation, 4) == 0.9833
    assert round(result.mlp.accuracy, 4) == 0.9805 and round(result.mlp.macro_f1, 4) == 0.9804
    assert round(result.linear.accuracy, 4) == 0.9191
    assert [result.mlp_confusion[a][p] for a, p in ((5, 3), (4, 9), (7, 9), (8, 3))] == [
        10,
        8,
        9,
        5,
    ]
