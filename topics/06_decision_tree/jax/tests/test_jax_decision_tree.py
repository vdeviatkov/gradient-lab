# ruff: noqa: E402
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from ml_scratch.jax.decision_tree.experiment import run_experiment
from ml_scratch.numpy.decision_tree.protocol import build_dataset

from ml_scratch.jax import decision_tree as backend
from ml_scratch.numpy import decision_tree as reference


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_tree_routing_and_pruning(criterion):
    data = build_dataset()
    config = backend.DecisionTreeConfig(criterion=criterion, max_depth=3)
    trees = [
        m.DecisionTreeClassifier().fit(data.train.features, data.train.labels, config)
        for m in (backend, reference)
    ]
    for split in (data.train, data.test):
        np.testing.assert_array_equal(*(tree.predict_many(split.features) for tree in trees))
    assert trees[0].prune(data.validation.features, data.validation.labels) == trees[1].prune(
        data.validation.features, data.validation.labels
    )
    np.testing.assert_array_equal(*(tree.reachable_nodes for tree in trees))


def test_ties_and_leaf_only():
    tree = backend.DecisionTreeClassifier().fit([[0, 0], [1, 1]], [0, 1])
    assert tree.feature[0] == 0 and tree.predict([0.5, 1]) == 0
    tree.fit([[0], [0]], [1, 0])
    assert tree.node_count == 1 and tree.predict([0]) == 0
    assert float(backend.gini_impurity([1, 1])) == 0.5
    assert float(backend.entropy_impurity([1, 1])) == 1.0
    with pytest.raises(ValueError):
        tree.fit([[1]], [2])


def test_depth_selection():
    result = run_experiment()
    assert (result.selected_depth, result.collapsed, result.pruned.nodes) == (2, 4, 13)
