"""
k-Means Clustering algorithm implementation.
"""

from __future__ import annotations
from typing import Literal, Optional, Tuple, Union, Sequence

import numpy as np

__all__ = ["kMeansClustering"]

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]

# Helper functions

def _ensure_2d_float(X: ArrayLike, name: str = "X") -> np.ndarray:
    """
    Ensure input is a 2-dimensional array of numeric values.
    """
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional; got {arr.ndim} dimensions.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.issubdtype(arr.dtype, np.number):
        try:
            arr = arr.astype(float, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be numeric.") from e
    else:
        arr = arr.astype(float, copy=False)
    return arr


def _ensure_1d_float(y: ArrayLike, name: str = "y") -> np.ndarray:
    """
    Ensure input is a 1-dimensional array of numeric values.
    """
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got {arr.ndim} dimensions.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.issubdtype(arr.dtype, np.number):
        try:
            arr = arr.astype(float, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be numeric.") from e
    else:
        arr = arr.astype(float, copy=False)
    return arr


def rng_from_seed(seed: Optional[int]) -> np.random.Generator:
    """
    Create a numpy random Generator from an optional seed.
    """
    if seed is None:
        return np.random.default_rng()
    else:
        if not isinstance(seed, (int, np.integer)):
            raise TypeError(f"Random seed must be an integer or None; got {seed}.")
        return np.random.default_rng(seed)


def _pairwise_distances(X_A: np.ndarray, X_B: np.ndarray, metric: str, p: Optional[int]) -> np.ndarray:
    """
    Calculates the pairwise distances of collections of points.

    Parameters
    ----------
    X_A: ndarray, shape (n_A, d)
        Input matrix A.
    X_B: ndarray, shape (n_B, d)
        Input matrix B.
    metric: str
        Distance metric, must be one of {"euclidean", "manhattan", "Lp"}
    p: int, optional
        Norm for Lp-distance calculation.

    Returns
    -------
    ndarray
        Pairwise distance between the input matrices.
    """
    if metric == "euclidean":
        diff = X_A[:, None, :] - X_B[None, :, :]
        return np.sqrt(np.sum(diff**2, axis=2))

    if metric == "manhattan":
        diff = np.abs(X_A[:, None, :] - X_B[None, :, :])
        return np.sum(diff, axis=2)
    
    if metric == "Lp":
        if p is None:
            p = 3
        if (not isinstance(p, (int, np.integer))) or (p < 3):
            raise ValueError(f"p for Lp-distance must be an integer greater than 2; got {p}.")
        diff = np.abs(X_A[:, None, :] - X_B[None, :, :])
        return np.sum(diff**p, axis=2) ** (1/p)

    raise ValueError(f'''Distance metric must be 'euclidean', 'manhattan', or 'Lp'; got {metric}.''')


def _assign_clusters(X: np.ndarray, centers: np.ndarray, metric: str, p: Optional[int]) -> np.ndarray:
    """
    Assign each point in X to the nearest cluster center.

    Parameters
    ----------
    X: ndarray, shape (n_samples, n_features)
        Input data points.
    centers: ndarray, shape (n_clusters, n_features)
        Cluster centers.
    metric: str
        Distance metric to use.
    p: int, optional
        Norm for Lp-distance calculation.

    Returns
    -------
    labels: ndarray, shape (n_samples,)
        Index of the cluster each sample belongs to.
    """
    X_arr = _ensure_2d_float(X, "X")
    centers = _ensure_2d_float(centers, "centers")
    distances = _pairwise_distances(X_arr, centers, metric, p)
    labels = np.argmin(distances, axis=1) # Assign each point to the nearest center.
    return labels


def _update_centers(X: np.ndarray, labels: np.ndarray, cur_centers: np.ndarray) -> np.ndarray:
    """
    Update clusters centers of mean of assigned points.
    
    Parameters
    ----------
    X: ndarray, shape (n_samples, n_features)
        Input data points.
    cur_centers: ndarray, shape (n_clusters, n_features)
        Current cluster centers.
    
    Returns
    -------
    new_centers: ndarray, shape (n_clusters, n_features)
        Updated cluster centers.
    """
    X_arr = _ensure_2d_float(X, "X")
    cur_centers = _ensure_2d_float(cur_centers, "cur_centers")
    labels = _ensure_1d_float(labels, "labels").astype(int)
    n_clusters = cur_centers.shape[0]
    new_centers = np.zeros_like(cur_centers)

    for k in range (n_clusters):
        cluster_points = X_arr[labels == k]
        if cluster_points.shape[0] > 0:
            new_centers[k] = np.mean(cluster_points, axis=0) # New center is the average of assigned points.
        else:
            new_centers[k] = cur_centers[k]  # If no points assigned, keep the old center.
    
    return new_centers


def _calculate_inertia(X: np.ndarray, centers: np.ndarray, labels: np.ndarray, metric: str, p: Optional[int]) -> float:
    """
    Calculate the inertia (sum of squared distances to closest cluster center).

    Parameters
    ----------
    X: ndarray, shape (n_samples, n_features)
        Input data points.
    centers: ndarray, shape (n_clusters, n_features)
        Cluster centers.
    labels: ndarray, shape (n_samples,)
        Index of the cluster each sample belongs to.
    metric: str
        Distance metric to use.
    p: int, optional
        Norm for Lp-distance calculation.

    Returns
    -------
    inertia: float
        Sum of squared distances of samples to their closest cluster center.
    """
    X_arr = _ensure_2d_float(X, "X")
    centers = _ensure_2d_float(centers, "centers")
    labels = _ensure_1d_float(labels, "labels").astype(int)
    inertia = 0.0

    for i in range (X_arr.shape[0]):
        center = centers[labels[i]]
        if metric == "euclidean":
            dist = np.linalg.norm(X_arr[i] - center)
        elif metric == "manhattan":
            dist = np.sum(np.abs(X_arr[i] - center))
        elif metric == "Lp":
            if p is None:
                p = 3
            dist = np.sum(np.abs(X_arr[i] - center) ** p) ** (1/p)
        else:
            raise ValueError(f"Distance metric must be 'euclidean', 'manhattan', or 'Lp'; got {metric}.")
        inertia += dist ** 2
    
    return inertia


# Main class

class kMeansClustering():
    """
    k-Means Clustering algorithm for unsupervised learning.

    Parameters
    ----------
    n_clusters: int
        The number of clusters to form.
    metric: str, optional (default="euclidean")
        Distance metric to use. Must be one of {"euclidean", "manhattan", "Lp"}.
    max_iter: int, optional (default=100)
        Maximum number of iterations of the k-means algorithm to run.
    tol: float, optional (default=1e-4)
        Relative tolerance with regards to center movement to declare convergence.
    random_state: Optional[int], optional (default=None)
        Seed for the random number generator for centroid initialization.
    p: int, optional (default=None)
        The Lp norm to use if metric is "Lp". Must be an integer greater than 2.
    """
    def __init__(self, n_clusters: int, *, metric: str = "euclidean", max_iter: int = 100, 
                 tol: float = 1e-4, random_state: Optional[int] = None, p: Optional[int] = None) -> None:
        # Parameter initialization and validation.
        self.n_clusters = n_clusters
        if (self.n_clusters <= 0) or (not isinstance(n_clusters, int)):
            raise ValueError(f"n_clusters must be a positive integer; got {n_clusters}.")
        self.metric = metric
        if self.metric not in {"euclidean", "manhattan", "Lp"}:
            raise ValueError(f"metric must be one of 'euclidean', 'manhattan', or 'Lp'; got {metric}.")
        self.max_iter = max_iter
        if (not isinstance(self.max_iter, (int, np.integer))) or (self.max_iter <= 0):
            raise ValueError(f"max_iter must be a positive integer; got {self.max_iter}.")
        self.tol = tol
        if (not isinstance(self.tol, (float, np.floating))) or (self.tol < 0):
            raise ValueError(f"tol must be a non-negative float; got {self.tol}.")
        self.random_state = random_state
        self.p = p
        if self.p is not None:
            if (not isinstance(self.p, (int, np.integer))) or (self.p < 3):
                raise ValueError(f"p for Lp-distance must be an integer greater than 2; got {self.p}.")

        self._X: Optional[np.ndarray] = None # training dataset.
        self.cluster_centers_: Optional[np.ndarray] = None # shape (n_clusters, n_features)
        self.labels_: Optional[np.ndarray] = None # labels of the training data, shape (n_samples,).
        self.inertia_: Optional[float] = None # Sum of squared distances of samples to their closest cluster center.


    def fit(self, X: ArrayLike) -> "kMeansClustering":
        """
        Fit the k-means clustering model.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Input data to fit the k-means model.
        
        Returns
        -------
        self: kMeansClustering
            The fitted k-means clustering instance.
        """
        self._X = _ensure_2d_float(X, "X")
        if self.n_clusters > self._X.shape[0]:
            raise ValueError(f"n_clusters ({self.n_clusters}) cannot be greater than the number of samples ({self._X.shape[0]}).")

        # Generate initial random centers.
        self.cluster_centers_ = []
        rng = rng_from_seed(seed=self.random_state)
        indices = rng.choice(self._X.shape[0], size=self.n_clusters, replace=False) # Select random points in the training set as initial centers.
        self.cluster_centers_ = self._X[indices]

        # Iteratively update centers until convergence.
        for iter in range (self.max_iter):
            old_centers = self.cluster_centers_.copy()
            self.labels_ = _assign_clusters(self._X, self.cluster_centers_, metric=self.metric, p=self.p)
            self.cluster_centers_ = _update_centers(self._X, self.labels_, old_centers)
            self.inertia_ = _calculate_inertia(self._X, self.cluster_centers_, self.labels_, metric=self.metric, p=self.p)
            center_shift = np.linalg.norm(self.cluster_centers_ - old_centers)
            if center_shift <= self.tol:
                break # Change in centers is within tolerance, stop iterating.
        
        self.labels_ = _assign_clusters(self._X, self.cluster_centers_, metric=self.metric, p=self.p)
        return self


    def predict(self, X_query: ArrayLike) -> np.ndarray:
        """
        Predict the closest cluster each sample in X_query belongs to.

        Parameters
        ----------
        X_query: array_like, shape (n_query, n_features)
            New data to predict cluster labels for.
        
        Returns
        -------
        labels: ndarray, shape (n_query,)
            Index of the cluster each sample belongs to.
        """
        Xq = _ensure_2d_float(X_query, "X_query")
        if self.cluster_centers_ is None:
            raise ValueError("k-Means model has not been fitted yet. Call 'fit' before 'predict'.")
        if Xq.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError(f"Input data must have the same number of features as the fitted data ({self.cluster_centers_.shape[1]}); got {Xq.shape[1]}.")
        labels_pred = _assign_clusters(Xq, self.cluster_centers_, metric=self.metric, p=self.p)
        return labels_pred


    def fit_predict(self, X: ArrayLike) -> np.ndarray:
        """
        Fit the k-means model to the data X and return the cluster labels.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Input data to fit the k-means model.
        
        Returns
        -------
        labels: ndarray, shape (n_samples,)
            Predicted index of the cluster each sample belongs to.
        """
        self.fit(X)
        if self.labels_ is None:
            raise RuntimeError("Unexpected error: labels_ is None after fitting the model.")
        return self.labels_

    
    def score(self, X_query: ArrayLike, y: ArrayLike) -> float:
        """
        Classification accuracy of the k-means model on the provided data.

        Parameters
        ----------
        X_query: array_like, shape (n_query, n_features)
            New data to predict cluster labels for.
        y: array_like, shape (n_query,)
            True labels for the data.
        
        Returns
        -------
        accuracy: float
            Classification accuracy of the model on the provided data.
        """
        from ..processing.postprocessing import accuracy_score
        y_true = _ensure_1d_float(y, "y")
        Xq = _ensure_2d_float(X_query, "X_query")
        y_pred = self.predict(Xq)
        accuracy = accuracy_score(y_true, y_pred)
        return accuracy