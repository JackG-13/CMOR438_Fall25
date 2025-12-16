import numpy as np
import pytest

from ML_CMOR438.unsupervised_learning.dbscan import DBSCAN, _euclidean_distance, _manhattan_distance, _Lp_distance


def test_distance_shape_and_symmetry_euclidean():
    X = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]])
    D = _euclidean_distance(X, X)
    assert D.shape == (3, 3)
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0.0)


def test_distance_feature_mismatch_raises():
    X1 = np.array([[0.0, 0.0]])
    X2 = np.array([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="same number of features"):
        _manhattan_distance(X1, X2)


def test_lp_distance_requires_positive_p():
    X = np.array([[0.0], [1.0]])
    with pytest.raises(ValueError, match="p must be a positive"):
        _Lp_distance(X, X, p=0)


def test_fit_no_core_points_all_outliers():
    # Points far apart, epsilon tiny => each point only neighbors itself (count=1)
    X = np.array([[0.0], [10.0], [20.0]])
    db = DBSCAN(epsilon=0.1, min_points=2, distance_metric=_euclidean_distance)
    db.fit(X)

    assert db.core_points_ == []
    assert db.clusters_ == []
    assert db.outliers_ == [0, 1, 2]
    assert db.neighbors_ is not None
    assert db.neighbors_.shape == (3, 3)


def test_fit_two_clusters_and_one_outlier():
    # Two tight clusters and one far outlier
    X = np.array([
        [0.00, 0.00],
        [0.05, 0.02],
        [0.02, 0.06],   # cluster A (3)
        [5.00, 5.00],
        [5.03, 5.01],
        [4.98, 5.04],   # cluster B (3)
        [100.0, 100.0], # outlier
    ])
    db = DBSCAN(epsilon=0.15, min_points=3, distance_metric=_euclidean_distance)
    db.fit(X)

    assert db.core_points_ is not None
    assert db.clusters_ is not None
    assert db.outliers_ is not None

    # Expect 2 clusters (order not guaranteed)
    assert len(db.clusters_) == 2

    # Compare as sets of indices
    clusters = [set(c) for c in db.clusters_]
    assert {0, 1, 2} in clusters
    assert {3, 4, 5} in clusters

    # Outlier should be index 6
    assert set(db.outliers_) == {6}


def test_neighbors_matrix_respects_epsilon():
    X = np.array([[0.0], [0.4], [1.0]])
    db = DBSCAN(epsilon=0.5, min_points=2)
    db.fit(X)

    # neighbor if distance <= 0.5
    # 0 <-> 1 are neighbors; 1 <-> 2 are not (dist 0.6)
    N = db.neighbors_
    assert N is not None
    assert N[0, 1] and N[1, 0]
    assert not N[1, 2]
    assert not N[2, 1]
