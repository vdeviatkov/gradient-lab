import numpy as np
import pytest
from ml_scratch.numpy.perceptron import Perceptron
from ml_scratch.numpy.perceptron.experiment import run_experiment

from ml_scratch.datasets import logic_gate_dataset


@pytest.mark.parametrize("gate", ["and", "or", "xor"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_seeded_gate_training(gate, shuffle):
    data = logic_gate_dataset(gate)
    model = Perceptron(2, seed=7)
    result = model.fit(data, shuffle=shuffle)
    assert result.converged == (gate != "xor")
    assert result == Perceptron(2, seed=7).fit(data, shuffle=shuffle)
    predictions = model.predict_many(x for x, _ in data)
    np.testing.assert_array_equal(predictions, [model.predict(x) for x, _ in data])
    assert (model.accuracy(data) == 1) == result.converged


def test_hand_computed_online_update_and_boundary():
    model = Perceptron(2, learning_rate=0.2)
    model.weights[:], model.bias = 0, 0
    assert model.predict([0, 0]) == 1
    model.fit((((2, -1), 0),), max_epochs=1, shuffle=False)
    np.testing.assert_allclose(model.weights, [-0.4, 0.2])
    assert model.bias == pytest.approx(-0.2)


@pytest.mark.parametrize("data", [(), (((0,), 0),), (((0, np.nan), 0),), (((0, 0), 2),)])
def test_invalid_data(data):
    with pytest.raises(ValueError):
        Perceptron(2).fit(data)


def test_invalid_config_and_experiment(capsys):
    for kwargs in ({"feature_count": 0}, {"feature_count": 2, "learning_rate": np.inf}):
        with pytest.raises(ValueError):
            Perceptron(**kwargs)
    with pytest.raises(ValueError):
        Perceptron(2).fit(logic_gate_dataset("and"), max_epochs=0)
    results = run_experiment()
    assert results[0][1].converged and not results[-1][1].converged
    assert "XOR" in capsys.readouterr().out
