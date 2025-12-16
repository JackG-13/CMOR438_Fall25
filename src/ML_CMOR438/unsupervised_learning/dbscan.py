"""
Implementation of the DBSCAN algorithm.
"""

from __future__ import annotations
from typing import Tuple, Optional, Sequence, List, Callable, Union

import numpy as np

__all__ = ["DBSCAN"]

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]

# Helper functions

def _ensure_2d_numeric(X: ArrayLike, name: str = "X") -> np.ndarray:
    """
    Ensure input data is 2-dimensional with numeric elements only.
    """
    X_arr = np.asarray(X)
    if X_arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional, got {X_arr.ndim} dimensions.")
    if X_arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.issubdtype(X_arr.dtype, np.number):
        try:
            X_arr = X_arr.astype(float)
        except (ValueError, TypeError) as e:
            raise ValueError(f"{name} must contain numeric values only.") from e
    else:
        X_arr = X_arr.astype(float)
    return X_arr

# Distance helpers

def _euclidean_distance(X1: ArrayLike, X2: ArrayLike, p: Optional[float] = 3) -> np.ndarray:
    """
    Compute the pairwise Euclidean distances between two sets of points.

    Parameters
    ----------
    X1: array_like, shape (n_1, d)
        First set of points.
    X2: array_like, shape (n_2, d)
        Second set of points.
    p: float, optional
        Placeholder for compatibility with Lp distance function.
        
    Returns
    -------
    distances: ndarray, shape (n_1, n_2)
        Pairwise Euclidean distances between points in X1 and X2.
    """
    X1_arr = _ensure_2d_numeric(X1, "X1")
    X2_arr = _ensure_2d_numeric(X2, "X2")
    if X1_arr.shape[1] != X2_arr.shape[1]:
        raise ValueError("X1 and X2 must have the same number of features.")
    dists = np.sqrt(((X1_arr[:, np.newaxis, :] - X2_arr[np.newaxis, :, :]) ** 2).sum(axis=2))
    return dists

def _manhattan_distance(X1: ArrayLike, X2: ArrayLike, p: Optional[float] = 3) -> np.ndarray:
    """
    Compute the pairwise Euclidean distances between two sets of points.

    Parameters
    ----------
    X1: array_like, shape (n_1, d)
        First set of points.
    X2: array_like, shape (n_2, d)
        Second set of points.
    p: float, optional
        Placeholder for compatibility with Lp distance function.
    
    Returns
    -------
    distances: ndarray, shape (n_1, n_2)
        Pairwise Manhattan distances between points in X1 and X2.
    """
    X1_arr = _ensure_2d_numeric(X1, "X1")
    X2_arr = _ensure_2d_numeric(X2, "X2")
    if X1_arr.shape[1] != X2_arr.shape[1]:
        raise ValueError("X1 and X2 must have the same number of features.")
    dists = np.abs(X1_arr[:, np.newaxis, :] - X2_arr[np.newaxis, :, :]).sum(axis=2)
    return dists


def _Lp_distance(X1: ArrayLike, X2: ArrayLike, p: float = 3) -> np.ndarray:
    """
    Compute the pairwise Euclidean distances between two sets of points.

    Parameters
    ----------
    X1: array_like, shape (n_1, d)
        First set of points.
    X2: array_like, shape (n_2, d)
        Second set of points.
    p: float, default = 3
        Order of the norm.
    
    Returns
    -------
    distances: ndarray, shape (n_1, n_2)
        Pairwise p-norm distances between points in X1 and X2.
    """
    X1_arr = _ensure_2d_numeric(X1, "X1")
    X2_arr = _ensure_2d_numeric(X2, "X2")
    if X1_arr.shape[1] != X2_arr.shape[1]:
        raise ValueError("X1 and X2 must have the same number of features.")
    if (p <= 0) or (not isinstance(p, (int, float))):
        raise ValueError("p must be a positive real number.")
    dists = pow((np.abs(X1_arr[:, np.newaxis, :] - X2_arr[np.newaxis, :, :])**p).sum(axis=2), 1/p)
    return dists


# Main Class

class DBSCAN():
    """
    Implementation of the DBSCAN clustering algorithm. 

    Attributes
    ----------
    epsilon: float
        Radius of the neighborhood around a point.
    min_points: int
        Minimum number of neighbors to determine a point as a core point.
    distance_metric: Callable
        Distance metric to calculate pairwise distances.
    p: Optional[float]
        Order of the norm for Lp distance metric.
    core_points_: List[int]
        List of indices of core points identified after fitting the model.
    neighbors_: ndarray
        Matrix of indicators showing whether points are neighbors.
    clusters_: List[List[int]]
        List of clusters identified after fitting the model.
    outliers_: List[int]
        List of indices of outlier points identified after fitting the model.
    """
    def __init__(self, epsilon: float, min_points: int, distance_metric: Callable = _euclidean_distance, p: Optional[float] = 3):
        if (epsilon <= 0) or (not isinstance(epsilon, (int, float))):
            raise ValueError(f"epsilon must be a positive real number; got {epsilon}.")
        self.epsilon = epsilon

        if (min_points <= 0) or (not isinstance(min_points, int)):
            raise ValueError(f"min_points must be a positive integer; got {min_points}.")
        self.min_points = min_points

        if distance_metric not in {_euclidean_distance, _manhattan_distance, _Lp_distance}:
            raise ValueError("distance_metric must be one of the predefined distance functions.")
        self.distance_metric = distance_metric
        self.p = p

        self.core_points_: Optional[List[int]] = None
        self.neighbors_: Optional[np.ndarray] = None
        self.clusters_: Optional[List[List[int]]] = None
        self.outliers_: Optional[List[int]] = None


    def _find_core_points(self, X: np.ndarray) -> List[int]:
        """
        Identify the core points in the data.

        Parameters
        ----------
        X: ndarray, shape (n_samples, n_features)
            Input data.
        
        Returns
        -------
        core_points: List[int]
            List of indices of core points.
        """
        n_samples = X.shape[0]
        dist = self.distance_metric(X, X, self.p)
        self.neighbors_ = dist <= self.epsilon # Update neighbor matrix.
        neighborhood_points = np.sum(self.neighbors_, axis=1) # Include self, consistent with sklearn.
        core_points = [i for i in range(n_samples) if neighborhood_points[i] >= self.min_points]
        return core_points
    
    
    def fit(self, X: ArrayLike) -> DBSCAN:
        """
        Fit the DBSCAN model to the data.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Input data.
        
        Returns
        -------
        self: DBSCAN
            Fitted DBSCAN instance.
        """
        X_arr = _ensure_2d_numeric(X, "X")
        n_samples = X_arr.shape[0]

        self.core_points_ = self._find_core_points(X_arr)
        self.outliers_ = []
        self.clusters_ = []
        core_points_set = set(self.core_points_) # For O(1) detection of whether a point is a core point.

        if len(self.core_points_) == 0: # If no core points, return empty clusters.
            self.outliers_ = list(range(n_samples))
            return self
        
        visited = np.zeros(n_samples, dtype=bool)
        for core_point in self.core_points_:
            if visited[core_point]:
                continue
            cur_cluster = [core_point]
            to_visit = [core_point]
            visited[core_point] = True
            while to_visit:
                cur_point = to_visit.pop() # DFS approach.
                neighbors = np.flatnonzero(self.neighbors_[cur_point])
                for neigh in neighbors:
                    if not visited[neigh]:
                        visited[neigh] = True
                        cur_cluster.append(neigh)
                        if neigh in core_points_set:
                            to_visit.append(neigh)
            self.clusters_.append(cur_cluster)
        self.outliers_ = [i for i in range(n_samples) if not visited[i]]

        return self




        

        
