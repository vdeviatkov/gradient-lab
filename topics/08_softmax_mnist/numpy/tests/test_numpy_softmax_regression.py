import math
import random

import numpy as np
import pytest
from ml_scratch.numpy.softmax_mnist import SoftmaxRegression, SoftmaxTrainingConfig, byte_images
from ml_scratch.numpy.softmax_mnist import model as numpy_model
from ml_scratch.numpy.softmax_mnist.experiment import run_experiment
from ml_scratch.numpy.softmax_mnist.metrics import multiclass_metrics

from ml_scratch.mnist import FILES, load_mnist_directory, mnist_directory

HAS_MNIST = all((mnist_directory() / name).is_file() for name in FILES)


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


@pytest.mark.parametrize("l2", [0.0, 1e-3])
def test_training_trajectory_and_evaluation_on_bytes_and_dense_examples(l2):
    images, labels = byte_problem()
    config = SoftmaxTrainingConfig(
        learning_rate=0.5, max_epochs=4, batch_size=16, seed=7, l2_regularization=l2
    )
    data = byte_images(images, labels, 23)
    dense = list(zip(data.features(), labels, strict=True))
    model = SoftmaxRegression(23, 4)
    result = model.fit(data, config)
    assert result.loss_per_epoch[-1] < result.loss_per_epoch[0]
    np.testing.assert_allclose(model.gradient(data), model.gradient(dense))
    np.testing.assert_array_equal(model.predictions(data), model.predictions(dense))
    assert model.confusion_matrix(data).sum() == len(labels)


def test_chunked_evaluation_matches_one_pass(monkeypatch):
    images, labels = byte_problem(count=50)
    data = byte_images(images, labels, 23)
    model = SoftmaxRegression(23, 4)
    model.fit(data, SoftmaxTrainingConfig(max_epochs=2, batch_size=8))
    whole = (model.cross_entropy(data, 1e-3), model.predictions(data), model.gradient(data))
    monkeypatch.setattr(numpy_model, "CHUNK", 7)
    assert model.cross_entropy(data, 1e-3) == pytest.approx(whole[0], rel=1e-14)
    np.testing.assert_array_equal(model.predictions(data), whole[1])
    np.testing.assert_allclose(model.gradient(data), whole[2], atol=1e-16)


def test_bytes_stay_bytes_and_scale_exactly():
    data = byte_images([bytes([0, 1, 255])], [0], 3)
    assert data.pixels.dtype == np.uint8 and data.pixels.nbytes == 3
    assert data.features(0).tolist() == [0.0, 1 / 255.0, 1.0]


def test_dense_examples_parameters_and_saturation():
    model = SoftmaxRegression(2, 3)
    assert model.cross_entropy([([1.0, 2.0], 0)]) == pytest.approx(math.log(3))
    model.set_parameters([1000.0, 0.0, -1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(model.weights, [[1000, 0], [-1000, 0], [0, 0]])
    assert model.cross_entropy([([1.0, 0.0], 1)]) == pytest.approx(2000.0)
    np.testing.assert_allclose(model.predict_probabilities([1.0, 0.0]), [1, 0, 0], atol=1e-300)
    copy = model.parameters()
    copy[0] = 5.0
    assert model.weights[0, 0] == 1000.0


def test_divergence_and_invalid_inputs():
    with pytest.raises(ArithmeticError):
        SoftmaxRegression(1, 2).fit(
            [([1e200], 0), ([-1e200], 1)], SoftmaxTrainingConfig(learning_rate=1e200, max_epochs=5)
        )
    model = SoftmaxRegression(2, 2)
    for data in ([], [([1.0], 0)], [([1.0, math.inf], 0)], [([1.0, 0.0], 2)], [([1.0, 0.0], 0.5)]):
        with pytest.raises(ValueError):
            model.cross_entropy(data)
    for bad in (lambda: SoftmaxRegression(0, 2), lambda: byte_images([b"\x00"], [0, 1], 1)):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(ValueError):
        model.set_parameters([0.0, math.nan, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        model.cross_entropy(byte_images([b"\x00\x00\x00"], [0], 3))


@pytest.mark.skipif(not HAS_MNIST, reason="MNIST is not downloaded; see scripts/download_mnist.sh")
def test_full_mnist_experiment_meets_the_criteria():
    result = run_experiment()  # Raises unless every recorded criterion holds.
    assert result.split_sizes == (54000, 6000, 10000) and result.parameter_count == 7850
    # Recorded values; the shuffle stream is shared, so these are reproduced.
    assert (result.selected.learning_rate, result.selected.l2_regularization) == (0.1, 0.0)
    assert round(result.test.accuracy, 4) == 0.9231 and round(result.test.macro_f1, 4) == 0.9220
    assert result.most_frequent_confusion == (9, 4, 40)
    assert result.baseline_accuracy == pytest.approx(0.1135)


def test_loaded_subset_is_byte_identical_to_files():
    if not HAS_MNIST:
        pytest.skip("MNIST is not downloaded")
    train, _ = load_mnist_directory(max_samples=5)
    data = byte_images(train.images, train.labels, 784)
    assert data.pixels.tobytes() == b"".join(train.images)


def blobs(seed=3, per_class=20, classes=3, width=6):
    """Learnable data: class k raises features 2k and 2k + 1; about half of all values are zero."""
    rng = random.Random(seed)
    examples = []
    for label in range(classes):
        for _ in range(per_class):
            row = [rng.choice((0.0, 0.0, rng.random() * 0.3)) for _ in range(width)]
            row[2 * label] += 0.6 + 0.4 * rng.random()
            row[2 * label + 1] += 0.6 + 0.4 * rng.random()
            examples.append((row, label))
    rng.shuffle(examples)
    return examples


def test_zero_model_loss_gradient_and_probabilities_by_hand():
    model = SoftmaxRegression(2, 3)
    data = [([1.0, 2.0], 0), ([0.0, -1.0], 2)]
    assert model.cross_entropy(data) == pytest.approx(math.log(3))
    assert model.predict_probabilities([5.0, 1.0]) == pytest.approx([1 / 3] * 3)
    assert model.predict([5.0, 1.0]) == 0  # Ties resolve to the lowest class.
    # dL/dw_k = mean (p_k - y_k) x with p = 1/3 everywhere.
    expected_rows = [
        [(1 / 3 - 1) * 1.0 / 2 + (1 / 3) * 0.0 / 2, (1 / 3 - 1) * 2.0 / 2 + (1 / 3) * -1.0 / 2],
        [(1 / 3) * 1.0 / 2 + (1 / 3) * 0.0 / 2, (1 / 3) * 2.0 / 2 + (1 / 3) * -1.0 / 2],
        [(1 / 3) * 1.0 / 2 + (1 / 3 - 1) * 0.0 / 2, (1 / 3) * 2.0 / 2 + (1 / 3 - 1) * -1.0 / 2],
    ]
    expected_biases = [(1 / 3 - 1 + 1 / 3) / 2, (2 / 3) / 2, (1 / 3 + 1 / 3 - 1) / 2]
    expected = [g for row in expected_rows for g in row] + expected_biases
    assert model.gradient(data) == pytest.approx(expected)


@pytest.mark.parametrize("l2", [0.0, 0.05])
def test_gradient_matches_central_differences(l2):
    data = blobs(per_class=4)
    model = SoftmaxRegression(6, 3)
    rng = random.Random(1)
    model.set_parameters([rng.uniform(-1, 1) for _ in range(model.parameter_count)])
    analytic = model.gradient(data, l2)
    base = model.parameters()
    for index in range(model.parameter_count):
        values = list(base)
        values[index] += 1e-6
        model.set_parameters(values)
        above = model.cross_entropy(data, l2)
        values[index] -= 2e-6
        model.set_parameters(values)
        below = model.cross_entropy(data, l2)
        assert analytic[index] == pytest.approx((above - below) / 2e-6, abs=1e-8)


def test_weight_decay_shrinks_untouched_weights_but_not_biases():
    # Feature 1 is always zero, so its weights receive no data gradient: only the penalty moves
    # them. Biases are never penalized.
    model = SoftmaxRegression(2, 2)
    model.set_parameters([0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    data = [([1.0, 0.0], 0), ([1.0, 0.0], 1)]
    model.fit(
        data,
        SoftmaxTrainingConfig(learning_rate=0.1, max_epochs=1, batch_size=0, l2_regularization=0.5),
    )
    assert model.weights[0][1] == pytest.approx(1.0 - 0.1 * 0.5 * 1.0)
    assert model.weights[1][1] == pytest.approx(-1.0 + 0.1 * 0.5 * 1.0)
    no_decay = SoftmaxRegression(2, 2)
    no_decay.set_parameters([0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    no_decay.fit(data, SoftmaxTrainingConfig(learning_rate=0.1, max_epochs=1, batch_size=0))
    assert no_decay.weights[0][1] == 1.0 and no_decay.biases.tolist() == [0.0, 0.0]


def test_confusion_matrix_and_metrics():
    model = SoftmaxRegression(1, 3)
    model.set_parameters([1.0, 0.0, -1.0, 0.0, 0.0, 0.0])  # Predicts 0 for x > 0, 2 for x < 0.
    data = [([1.0], 0), ([2.0], 1), ([-1.0], 2), ([-3.0], 2), ([0.5], 0)]
    confusion = model.confusion_matrix(data)
    assert confusion.tolist() == [[2, 0, 0], [1, 0, 0], [0, 0, 2]]
    metrics = multiclass_metrics(confusion)
    assert metrics.accuracy == pytest.approx(4 / 5)
    assert metrics.per_class_precision == pytest.approx((2 / 3, 0.0, 1.0))
    assert metrics.per_class_recall == pytest.approx((1.0, 0.0, 1.0))
    assert metrics.per_class_f1 == pytest.approx((0.8, 0.0, 1.0))  # Never predicted: defined as 0.
    assert metrics.macro_f1 == pytest.approx(0.6)
    for bad in ([], [[1, 0]], [[0, 0], [0, 0]], [[1, -1], [0, 1]], [[1.5, 0], [0, 1]]):
        with pytest.raises(ValueError):
            multiclass_metrics(bad)
