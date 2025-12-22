import numpy as np
import pytest

from ML_CMOR438.supervised_learning.knn import (
    kNNClassifier,
    kNNRegressor,
    _neighbors,
    _weights_from_distances,
)


def test_classifier_predict_proba_shape_and_rows_sum_to_one():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    clf = kNNClassifier(n_neighbors=3, weights="uniform")
    clf.fit(X, y)

    proba = clf.predict_proba(np.array([[0.1], [2.9]]))
    assert proba.shape == (2, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_classifier_distance_weights_handle_exact_match():
    # Query exactly equals a training point -> distance==0 -> weight should select only zero-dist neighbors
    X_train = np.array([[0.0], [1.0], [2.0]])
    X_query = np.array([[1.0]])  # exact match to index 1

    dist, idx = _neighbors(X_train, X_query, n_neighbors=2, metric="euclidean", p=None)
    w = _weights_from_distances(dist, method="distance")

    # With an exact match, one neighbor has weight 1, others 0
    assert w.shape == dist.shape
    assert np.isclose(w.sum(), 1.0)
    assert np.all((w == 0.0) | (w == 1.0))


def test_regressor_predict_is_weighted_average():
    # Simple 1D line y=x, query near 1.0 should be near 1.0
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 1.0, 2.0, 3.0])

    reg = kNNRegressor(n_neighbors=2, weights="distance")
    reg.fit(X, y)

    pred = reg.predict(np.array([[1.1], [2.6]]))
    assert pred.shape == (2,)
    assert np.all(np.isfinite(pred))
    assert 0.0 <= pred[0] <= 2.0
    assert 1.5 <= pred[1] <= 3.0


def test_predict_before_fit_raises():
    clf = kNNClassifier(n_neighbors=1)
    with pytest.raises(RuntimeError, match="not fitted"):
        clf.predict_proba(np.array([[0.0]]))

    reg = kNNRegressor(n_neighbors=1)
    with pytest.raises(RuntimeError, match="not fitted"):
        reg.predict(np.array([[0.0]]))


def test_feature_mismatch_raises():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 1])

    clf = kNNClassifier(n_neighbors=1).fit(X, y)
    with pytest.raises(ValueError, match="equal amount of features"):
        clf.predict_proba(np.array([[0.0, 1.0]]))

    reg = kNNRegressor(n_neighbors=1).fit(X, y.astype(float))
    with pytest.raises(ValueError, match="equal amount of features"):
        reg.predict(np.array([[0.0, 1.0]]))


def test_neighbors_raises_when_k_exceeds_training_size():
    X_train = np.array([[0.0], [1.0]])
    X_query = np.array([[0.2]])

    with pytest.raises(ValueError, match="cannot exceed size of training set"):
        _neighbors(X_train, X_query, n_neighbors=3, metric="euclidean", p=None)
