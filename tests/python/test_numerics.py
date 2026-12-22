import numpy as np

from ml_scratch.numpy.validation import binary_loss, sigmoid


def test_sigmoid_and_weighted_binary_loss_at_saturation():
    scores = np.array([-1000.0, 0.0, 1000.0])
    with np.errstate(over="raise"):
        np.testing.assert_array_equal(sigmoid(scores), [0, 0.5, 1])
        loss = binary_loss(scores, np.array([1, 1, 0]), positive_class_weight=2)
        np.testing.assert_allclose(loss, [2000, 2 * np.log(2), 1000])
