import copy
import math

import numpy as np
import pytest
from ml_scratch.numpy.backpropagation import (
    Activation,
    DenseLayer,
    FeedForwardNetwork,
    Loss,
    NetworkTrainingConfig,
    check_gradient,
    check_network_gradient,
    forward_difference_gradient,
    numerical_gradient,
)
from ml_scratch.numpy.backpropagation.config import mt19937
from ml_scratch.numpy.backpropagation.experiment import run_experiment
from ml_scratch.numpy.backpropagation.protocol import (
    BINARY_DATA,
    CONFIGURATIONS,
    REGRESSION_DATA,
    build_spiral,
)

ID, S, T, R = Activation.IDENTITY, Activation.SIGMOID, Activation.TANH, Activation.RELU
MSE, BCE, SOFTMAX = Loss.MEAN_SQUARED_ERROR, Loss.BINARY_CROSS_ENTROPY, Loss.SOFTMAX_CROSS_ENTROPY
SPIRAL = build_spiral()


def data_for(loss):
    return {MSE: REGRESSION_DATA, BCE: BINARY_DATA}.get(loss, SPIRAL.train[:60])


@pytest.mark.parametrize("name,layers,loss", CONFIGURATIONS)
def test_batched_passes_match_central_differences(name, layers, loss):
    data = data_for(loss)
    network = FeedForwardNetwork(layers, loss, 20260910)
    np.testing.assert_allclose(
        network.forward_many([x for x, _ in data]),
        [network.forward(x) for x, _ in data],
        rtol=1e-13,
    )
    assert check_network_gradient(network, data).relative_error < 1e-8


def test_flat_storage_views_and_deep_copies():
    network = FeedForwardNetwork((DenseLayer(2, 3, T), DenseLayer(3, 2)), MSE, seed=4)
    network.set_parameters(np.arange(network.parameter_count, dtype=float))
    np.testing.assert_array_equal(network.weights[0], [[0, 1], [2, 3], [4, 5]])
    np.testing.assert_array_equal(network.biases[1], [15, 16])
    parameters = network.parameters()
    parameters[0] = 99  # parameters() is a copy.
    assert network.weights[0][0, 0] == 0
    clone = copy.deepcopy(network)
    clone._flat[0] = 42  # The copy's views follow its own storage, and only its own.
    assert clone.weights[0][0, 0] == 42 and network.weights[0][0, 0] == 0


def test_training_reduces_loss():
    layers = (DenseLayer(2, 6, T), DenseLayer(6, 3))
    config = NetworkTrainingConfig(learning_rate=0.5, max_epochs=40, batch_size=32, seed=3)
    network = FeedForwardNetwork(layers, SOFTMAX, 9)
    result = network.fit(SPIRAL.train, config)
    assert result.epochs == 40 and not result.converged
    assert result.loss_per_epoch[-1] < result.loss_per_epoch[0]
    converged = FeedForwardNetwork((DenseLayer(2, 4, T), DenseLayer(4, 1)), BCE, 20260910)
    trained = converged.fit(BINARY_DATA, NetworkTrainingConfig(0.5, 20000, target_loss=0.02))
    assert trained.converged and trained.loss_per_epoch[-1] <= 0.02


def test_checker_matches_central_differences_are_second_order():
    network = FeedForwardNetwork((DenseLayer(2, 3, T), DenseLayer(3, 3)), SOFTMAX, seed=1)
    data = SPIRAL.train[:30]
    analytic = network.gradient(data)
    numerical = numerical_gradient(network, data)
    assert check_gradient(analytic, numerical).passed

    def error(estimate, epsilon):
        return check_gradient(analytic, estimate(network, data, epsilon)).relative_error

    central = error(numerical_gradient, 1e-2) / error(numerical_gradient, 1e-3)
    forward = error(forward_difference_gradient, 1e-2) / error(forward_difference_gradient, 1e-3)
    assert central == pytest.approx(100, rel=0.05) and forward == pytest.approx(10, rel=0.05)
    corrupted = analytic.copy()
    corrupted[4] *= 1.01
    result = check_gradient(corrupted, numerical)
    assert not result.passed and result.worst_parameter == 4


def test_stable_saturated_losses_and_divergence():
    bce = FeedForwardNetwork((DenseLayer(1, 1),), BCE)
    bce.set_parameters([1000.0, 0.0])
    assert bce.loss([((1.0,), (0.0,))]) == pytest.approx(1000.0)
    softmax = FeedForwardNetwork((DenseLayer(1, 3),), SOFTMAX)
    softmax.set_parameters([1000.0, -1000.0, 0.0, 0.0, 0.0, 0.0])
    assert math.isfinite(softmax.loss([((1.0,), (0.0, 1.0, 0.0))]))
    assert softmax.predict([1.0]).sum() == pytest.approx(1.0)
    diverging = FeedForwardNetwork((DenseLayer(1, 1),), MSE, seed=1)
    with pytest.raises(ArithmeticError):
        diverging.fit([((1e3,), (1.0,))], NetworkTrainingConfig(learning_rate=10, max_epochs=200))


def test_invalid_inputs():
    network = FeedForwardNetwork((DenseLayer(2, 1),), MSE)
    for data in ([], [((1.0,), (1.0,))], [((1.0, 2.0), (1.0, 2.0))], [((math.nan, 0.0), (1.0,))]):
        with pytest.raises(ValueError):
            network.loss(data)
    for values in ([0.0], [0.0, math.inf, 0.0]):
        with pytest.raises(ValueError):
            network.set_parameters(values)
    for bad in (([], []), ([1.0], [1.0, 2.0]), ([[1.0]], [[1.0]])):
        with pytest.raises(ValueError):
            check_gradient(*bad)
    with pytest.raises(ValueError):
        numerical_gradient(network, [((0.0, 0.0), (1.0,))], epsilon=0)
    with pytest.raises(ValueError):
        FeedForwardNetwork((DenseLayer(2, 1, S),), BCE)


def test_numpy_experiment_meets_criteria():
    result = run_experiment()  # Raises unless every recorded criterion holds.
    assert [c.parameters for c in result.configurations] == [6, 27, 22, 17, 51, 103, 81]
    assert f"{result.step_sizes[0].central:.3e}" == "5.329e-04"
    assert result.detection.worst_parameter == 7
    # Recorded 4000-epoch values; the shuffle stream and initialization are shared.
    assert (result.linear.train, result.linear.validation, result.linear.test) == pytest.approx(
        (139 / 270, 48 / 90, 48 / 90)
    )
    assert (result.mlp.train, result.mlp.validation, result.mlp.test) == (1, 1, 1)
    assert f"{result.trajectory[0].largest_gradient:.3e}" == "9.913e-02"
    assert not result.trajectory[2].result.passed  # The documented norm-ratio degeneracy.


def test_checkpoints_round_trip(tmp_path):
    layers = (DenseLayer(2, 5, R), DenseLayer(5, 3))
    network = FeedForwardNetwork(layers, SOFTMAX, 31)
    ours = tmp_path / "numpy.checkpoint"
    network.fit(SPIRAL.train[:40], NetworkTrainingConfig(max_epochs=5, batch_size=8))
    network.save(ours)
    restored = FeedForwardNetwork.load(ours)
    assert type(restored) is FeedForwardNetwork and restored.layers == layers
    np.testing.assert_array_equal(restored.parameters(), network.parameters())


def test_mt19937_reproduces_the_cpp_standard_engine():
    # The C++ standard requires the 10000th output of a default-constructed std::mt19937
    # (seed 5489) to be 4123659995.
    engine = mt19937(5489)
    for _ in range(9999):
        engine.getrandbits(32)
    assert engine.getrandbits(32) == 4123659995
    with pytest.raises(ValueError):
        mt19937(-1)


def test_checkpoint_reads_older_versions_and_rejects_what_it_cannot_restore(tmp_path):
    path = tmp_path / "network.checkpoint"
    # Version 1 predates the normalization, dropout, and residual fields.
    path.write_text("ml_scratch_feedforward 1\nloss 2\nlayers 1\n2 3 0\nparameters 9\n" + "1\n" * 9)
    restored = FeedForwardNetwork.load(path)
    assert restored.layers == (DenseLayer(2, 3),) and restored.parameters().tolist() == [1.0] * 9
    path.write_text("ml_scratch_feedforward 2\nloss 0\nlayers 1\n1 1 3 0 0\nparameters 2\n2\n3\n"
                    "statistics 0\n")  # fmt: skip
    assert FeedForwardNetwork.load(path).parameters().tolist() == [2.0, 3.0]

    layer = "ml_scratch_feedforward 3\nloss 2\nlayers 1\n2 3 {}\nparameters 9\n" + "0\n" * 9
    for text in (
        "something 1\n",
        "ml_scratch_feedforward 4\nloss 2\n",
        "ml_scratch_feedforward 1\nloss 7\n",
        "ml_scratch_feedforward 1\nloss 2\nlayers 0\nparameters 0\n",
        "ml_scratch_feedforward 1\nloss 2\nlayers 1\n2 3 0\nparameters 4\n1\n2\n3\n4\n",
        "ml_scratch_feedforward 1\nloss 2\nlayers 1\n2 3 0\nparameters 9\n1\n2\n",
        "ml_scratch_feedforward 1\nloss 2\nlayers 1\n2 3 0\nparameters 9\n" + "x\n" * 9,
        "ml_scratch_feedforward 1\nloss 2\nlayers 1\n2 3 99\nparameters 9\n",
        "ml_scratch_feedforward 1\nloss 2\nlayers 1\n2 -3 0\nparameters 9\n",
        layer.format("4 0 0 0"),  # leaky rectifier
        layer.format("0 1 0 0"),  # batch normalization
        layer.format("0 0 0.5 0"),  # dropout
        layer.format("0 0 0 1"),  # residual skip
        layer.format("0 0 0 0") + "statistics 4\n",
        layer.format("0 0 0 0") + "nan\n",
        "ml_scratch_feedforward 1\nloss 2\nlayers 1\n2 1 0\nparameters 3\n1\ninf\n2\n",
    ):
        path.write_text(text)
        with pytest.raises(ValueError):
            FeedForwardNetwork.load(path)
    with pytest.raises(FileNotFoundError):
        FeedForwardNetwork.load(tmp_path / "missing.checkpoint")
