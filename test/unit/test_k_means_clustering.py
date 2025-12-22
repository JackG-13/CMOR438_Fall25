import numpy as np
import pytest

from ML_CMOR438.unsupervised_learning.k_means_clustering import (
    kMeansClustering,
    _pairwise_distances,
    _assign_clusters,
    _update_centers,
    _calculate_inertia,
)


def test_pairwise_distances_shapes_and_metric_validation():
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    C = np.array([[0.0, 0.0], [2.0, 0.0]])

    D = _pairwise_distances(X, C, metric="euclidean", p=None)
    assert D.shape == (2, 2)
    assert np.isclose(D[0, 0], 0.0)
    assert np.isclose(D[1, 0], 1.0)

    with pytest.raises(ValueError, match="Distance metric must be"):
        _pairwise_distances(X, C, metric="bad_metric", p=None)


def test_assign_clusters_basic():
    X = np.array([[0.0], [0.9], [10.0]])
    centers = np.array([[0.0], [10.0]])
    labels = _assign_clusters(X, centers, metric="euclidean", p=None)
    assert labels.shape == (3,)
    assert np.array_equal(labels, np.array([0, 0, 1]))


def test_update_centers_keeps_center_if_empty_cluster():
    X = np.array([[0.0], [0.1], [0.2]])
    labels = np.array([0, 0, 0])  # cluster 1 is empty
    cur_centers = np.array([[0.0], [5.0]])

    new_centers = _update_centers(X, labels, cur_centers)
    assert np.isclose(new_centers[0, 0], np.mean(X[:, 0]))
    assert np.isclose(new_centers[1, 0], 5.0)  # unchanged


def test_inertia_nonnegative_and_zero_when_points_at_centers():
    X = np.array([[0.0], [1.0]])
    centers = np.array([[0.0], [1.0]])
    labels = np.array([0, 1])

    inertia = _calculate_inertia(X, centers, labels, metric="euclidean", p=None)
    assert inertia >= 0.0
    assert np.isclose(inertia, 0.0)


def test_fit_predict_two_well_separated_clusters():
    # Two tight blobs far apart
    X = np.array([
        [0.00, 0.00],
        [0.10, 0.05],
        [-0.05, 0.10],
        [10.0, 10.0],
        [10.1, 10.0],
        [9.9, 10.2],
    ])

    km = kMeansClustering(n_clusters=2, random_state=0, max_iter=50, tol=1e-10)
    labels = km.fit_predict(X)

    assert km.cluster_centers_ is not None
    assert km.labels_ is not None
    assert km.inertia_ is not None
    assert labels.shape == (X.shape[0],)
    assert set(labels.tolist()) == {0, 1}

    # Cluster membership should separate first three vs last three (up to label permutation)
    c0 = set(np.where(labels == 0)[0].tolist())
    c1 = set(np.where(labels == 1)[0].tolist())
    assert ({0, 1, 2} == c0 and {3, 4, 5} == c1) or ({0, 1, 2} == c1 and {3, 4, 5} == c0)


def test_predict_before_fit_raises():
    km = kMeansClustering(n_clusters=2, random_state=0)
    with pytest.raises(ValueError, match="has not been fitted"):
        km.predict(np.array([[0.0, 0.0]]))


def test_fit_raises_if_n_clusters_gt_n_samples():
    X = np.array([[0.0], [1.0]])
    km = kMeansClustering(n_clusters=3)
    with pytest.raises(ValueError, match="cannot be greater than the number of samples"):
        km.fit(X)


def test_predict_feature_mismatch_raises():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [10.0, 10.0]])
    km = kMeansClustering(n_clusters=2, random_state=0).fit(X)

    with pytest.raises(ValueError, match="same number of features"):
        km.predict(np.array([[0.0, 1.0, 2.0]]))