import pytest
from ml_scratch.numpy.softmax_mnist.experiment import run_experiment
from ml_scratch.numpy.softmax_mnist.protocol import CANDIDATES

from ml_scratch.mnist import FILES, load_mnist_directory, mnist_directory

HAS_MNIST = all((mnist_directory() / name).is_file() for name in FILES)


def test_protocol_runs_end_to_end_on_a_synthetic_idx_directory(synthetic_mnist):
    result = run_experiment(
        synthetic_mnist, sweep_epochs=2, final_epochs=4, validation_size=20, check=False
    )
    assert result.split_sizes == (100, 20, 40)
    assert result.validation_counts == (2,) * 10
    assert len(result.candidates) == len(CANDIDATES) and len(result.loss_per_epoch) == 4
    assert result.selected.validation_accuracy == max(
        c.validation_accuracy for c in result.candidates
    )
    assert sum(map(sum, result.confusion)) == 40
    assert result.test.accuracy == pytest.approx(
        sum(result.confusion[k][k] for k in range(10)) / 40
    )
    assert result.parameter_count == 10 * 17
    assert result.test.accuracy > result.baseline_accuracy
    with pytest.raises(RuntimeError, match="criteria"):
        run_experiment(
            synthetic_mnist, sweep_epochs=1, final_epochs=1, validation_size=20, max_samples=30
        )


@pytest.mark.skipif(not HAS_MNIST, reason="MNIST is not downloaded; see scripts/download_mnist.sh")
def test_real_mnist_subset_learns():
    train, test = load_mnist_directory(max_samples=3000)
    assert (train.rows, train.columns) == (28, 28) and len(test.labels) == 3000
    result = run_experiment(
        max_samples=3000, sweep_epochs=1, final_epochs=3, validation_size=500, check=False
    )
    assert result.split_sizes == (2500, 500, 3000)
    # A sanity floor for 2500 images and three epochs (measured 0.79), far above chance.
    assert result.test.accuracy > 0.7 > 6 * result.baseline_accuracy
    assert result.loss_per_epoch[-1] < result.loss_per_epoch[0]
