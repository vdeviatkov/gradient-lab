"""Train on fixed data and choose the decision threshold using validation F1 only."""

import argparse

import ml_scratch.numpy.logistic_regression as numpy_backend

from .protocol import (
    CANDIDATE_THRESHOLDS,
    SEED,
    TEST_DATA,
    TRAINING_DATA,
    VALIDATION_DATA,
    ExperimentResult,
)


def run_experiment(seed=SEED):
    return run_with(numpy_backend, seed)


def run_with(backend, seed=SEED):
    model = backend.BinaryLogisticRegression(1)
    trained = model.fit(
        TRAINING_DATA,
        backend.LogisticTrainingConfig(max_epochs=2000, batch_size=4, seed=seed, target_loss=0.30),
    )
    selection = backend.select_threshold_for_f1(
        [y for _, y in VALIDATION_DATA],
        model.predict_probabilities([x for x, _ in VALIDATION_DATA]),
        CANDIDATE_THRESHOLDS,
    )
    result = ExperimentResult(
        trained,
        tuple(model.weights),
        model.bias,
        selection,
        backend.classification_metrics([y for _, y in TEST_DATA], [0] * len(TEST_DATA)),
        model.evaluate(TEST_DATA),
        model.evaluate(TEST_DATA, selection.threshold),
    )
    if not trained.converged or result.selected.f1 <= max(result.default.f1, result.baseline.f1):
        raise RuntimeError("logistic experiment failed its held-out F1 or convergence criteria")
    return result


def main(run=run_experiment, title="NumPy"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(f"{title} logistic regression experiment (seed={args.seed})")
    result = run(args.seed)
    print(
        f"epochs={result.training.epochs}, BCE={result.training.loss_per_epoch[-1]:.6f}, "
        f"weight={result.weights[0]:.6f}, bias={result.bias:.6f}"
    )
    print(
        f"validation-selected threshold={result.selection.threshold:.2f}, "
        f"validation F1={result.selection.metrics.f1:.6f}"
    )
    for name in ("baseline", "default", "selected"):
        print(f"{name} test: {getattr(result, name)}")


if __name__ == "__main__":
    main()
