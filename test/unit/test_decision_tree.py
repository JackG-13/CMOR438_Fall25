
import numpy as np
import pytest

from ML_CMOR438.supervised_learning.decision_trees import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    _entropy_impurity,
    _gini_impurity,
    _optimal_split,
)


def test_classifier_perfect_separable_entropy():
    # Perfectly separable on feature 0 at threshold 0.5
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    y = np.array([0, 0, 1, 1])

    clf = DecisionTreeClassifier(impurity_measure=_entropy_impurity, max_depth=None, min_gain=0.0)
    clf.fit(X, y)

    pred = clf.predict(X)
    assert np.array_equal(pred, y)
    assert clf.score(X, y) == 1.0


def test_classifier_gini_predict_dtype_and_values():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    clf = DecisionTreeClassifier(impurity_measure=_gini_impurity, min_gain=0.0)
    clf.fit(X, y)

    pred = clf.predict(np.array([[0.1], [2.9]]))
    assert pred.dtype.kind in {"i", "u"}  # int / uint
    assert set(pred.tolist()).issubset({0, 1})


def test_regressor_piecewise_constant_fit_and_predict():
    # y = 0 for x<=0.5, y = 10 for x>0.5
    X = np.array([[0.0], [0.2], [0.8], [1.0]])
    y = np.array([0.0, 0.0, 10.0, 10.0])

    reg = DecisionTreeRegressor(min_gain=0.0)
    reg.fit(X, y)

    pred = reg.predict(np.array([[0.1], [0.9]]))
    assert pred.dtype.kind == "f"
    assert np.allclose(pred, np.array([0.0, 10.0]), atol=1e-8)


def test_predict_before_fit_raises():
    clf = DecisionTreeClassifier()
    with pytest.raises(ValueError, match="Model has not been fit"):
        clf.predict(np.array([[0.0], [1.0]]))


def test_fit_shape_mismatch_raises():
    clf = DecisionTreeClassifier()
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1])  # wrong length
    with pytest.raises(ValueError, match="Number of samples in X and y must be equal"):
        clf.fit(X, y)


def test_optimal_split_finds_expected_feature_and_threshold():
    # Best split is feature 0 between 0 and 1 => threshold 0.5, with positive gain
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    y = np.array([0, 0, 1, 1])

    feat, thr, parent_imp, gain = _optimal_split(X, y, impurity_measure=_entropy_impurity, tree_type="Classifier")
    assert feat == 0
    assert np.isclose(thr, 0.5)
    assert gain > 0.0
    assert parent_imp > 0.0