"""
k-Nearest Neighbors algorithm implementation. Supports classification and regression tasks.
"""

from __future__ import annotations
from typing import Literal, Optional, Tuple, Union, Sequence
from .distance_metrics import *

import numpy as np

__all__ = [
    "kNNClassifier",
    "kNNRegressor"
]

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


def _ensure_1d(y: ArrayLike, name: str = "y") -> np.ndarray:
    """
    Ensure input array is 1-dimensional.
    """
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got {arr.ndim} dimensions.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return arr


def _rng_from_seed(seed: Optional[int]) -> np.random.Generator:
    if seed is None:
        return np.random.default_rng()
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("Input seed is not an integer.")
    return np.random.default_rng(int(seed))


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


def _neighbors(X_train: np.ndarray, X_query: np.ndarray, n_neighbors: int, metric: str, p: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (distances, indices) of the n_neighbors nearest neighbors in X_train for each query based on the given metric.
    Distances and indices are sorted per query row.

    Parameters
    ----------
    X_train: ndarray, shape (n_samples, d)
        Array of coordinates in the training set.
    X_query: ndarray, shape (n_query, d)
        Array of corrdinates in the query.
    n_neighbors: int
        Number of neighbors to locate for each query.
    metric: str
        Distance metric.
    p: int, optional
        Norm for Lp-distance calculation.
    
    Returns
    -------
    distances: ndarray, shape (n_query, n_neighbors)
        The n_neighbors nearest distances from each query, sorted ascendingly.
    indices: ndarray, shape (n_query, n_neighbors)
        The indices of the n_neighbors nearest neighbors of each query, sorted by distance ascendingly.
    """
    dist = _pairwise_distances(X_query, X_train, metric=metric, p=p)
    if n_neighbors > X_train.shape[0]:
        raise ValueError(f"n_neighbors cannot exceed size of training set; got {n_neighbors} and {X_train.shape[0]}.")
    
    # Indices of the k nearest neighbors, not sorted.
    k_nearest_indices = np.argpartition(dist, kth=n_neighbors-1, axis=1)[:, :n_neighbors]
    row_indices = np.arange(dist.shape[0])[:, None] # [:, None] converts shape from (n_query, ) to (n_query, 1)
    k_nearest_dist = dist[row_indices, k_nearest_indices]
    order = np.argsort(k_nearest_dist, axis=1)
    distances = k_nearest_dist[row_indices, order]
    indices = k_nearest_indices[row_indices, order]
    return distances, indices


def _weights_from_distances(dist: np.ndarray, method: str, eps: float = 1e-12) -> np.ndarray:
    """
    Compute neighbor weights from distances (non-normalized). 

    - uniform: all 1s
    - distance: 1 / d, but if any d==0 for a query, give weight 1 to d==0 neighbors and 0 to others.

    Parameters
    ----------
    dist: ndarray, shape (n_query, k)
        Distances of the k nearest neighbors.
    method: str, {"uniform", "distance"}
        Weighting method.
    eps: float, default = 1e-12
        For numeriacal stability when inverting distances.
    """
    if method == "uniform":
        return np.ones_like(dist, dtype=float)
    
    if method == "distance":
        zero_mask = (dist <= eps)
        w = np.empty_like(dist, dtype=float)
        any_zero = zero_mask.any(axis=1)
        if np.any(any_zero):
            w[any_zero] = zero_mask[any_zero].astype(float)
        if np.any(~any_zero):
            w[~any_zero] = 1.0 / np.maximum(dist[~any_zero], eps)
        return w
    
    raise ValueError(f'''Weighting method must be 'uniform' or 'distance'; got {method}.''')


# Base model of shared functionality.

class _KNNBase:
    def __init__(self, n_neighbors: int = 5, *, metric: Literal["manhattan", "euclidean", "Lp"] = "euclidean",
                 weights: Literal["uniform", "distance"] = "uniform", p: Optional[int] = None) -> None:
        if metric not in set(["manhattan", "euclidean", "Lp"]):
            raise ValueError(f'''Distance metric must be one of 'euclidean', 'manhattan', 'Lp'; got {metric}.''')
        if weights not in set(["uniform", "distance"]):
            raise ValueError(f'''Weighting method must be 'uniform' or 'distance'; got {weights}.''')
        if (not isinstance(n_neighbors, (int, np.integer))) or n_neighbors < 1:
            raise ValueError(f"n_neighbors must be an integer of at least 1; got {n_neighbors}.")
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self.p = p
        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None

    def fit(self, X: ArrayLike, y: ArrayLike):
        """
        Fit the model.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Training features.
        y : array_like, shape (n_samples,)
            Training targets (regression) or labels (classification).

        Returns
        -------
        self
        """
        X_arr = _ensure_2d_float(X, "X")
        y_arr = _ensure_1d(y, "y")
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError(f"Lengths of X and y must match; got {X_arr.shape[0]} and {len(y)}.")
        if self.n_neighbors > X_arr.shape[0]:
            raise ValueError(f"n_neighbors cannot exceed length of X; got {self.n_neighbors} and {X_arr.shape[0]}.")
        self._X = X_arr
        self._y = y_arr
        return self
    
    def _check_is_fitted(self) -> Tuple[np.ndarray, np.ndarray]:
        if (self._X is None) or (self._y is None):
            raise RuntimeError("Model is not fitted. Run fit(X, y) first.")
        return self._X, self._y
    
    def _kneighbors(self, X_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_train, _ = self._check_is_fitted()
        Xq = _ensure_2d_float(X_query, "X_query")
        if Xq.shape[1] != X_train.shape[1]:
            raise ValueError(f"X_query and training set must have equal amount of features; got {Xq.shape[1]} and {X_train.shape[1]}.")
        return _neighbors(X_train, Xq, self.n_neighbors, metric=self.metric, p=self.p)
    

# Classification model.

class kNNClassifier(_KNNBase):
    """
    k-Nearest Neighbors classifier.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors to use.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance metric.
    weights : {"uniform", "distance"}, default="uniform"
        Weighting method.
    norm: int, optional.
        Norm for Lp-distance calculation.

    Notes
    -----
    - `predict_proba` returns class probabilities ordered by sorted class labels.
    - When `weights="distance"` and a query has any zero-distance neighbors,
      only those neighbors are used (uniformly) to avoid division-by-zero.
    """
    def __init__(self, n_neighbors: int = 5, *, metric: Literal["euclidean", "manhattan"] = "euclidean",
                 weights: Literal["uniform", "distance"] = "uniform", p: Optional[int] = None):
        super().__init__(n_neighbors=n_neighbors, metric=metric, weights=weights, p=p)
        self.classes_: Optional[np.ndarray] = None  # learned label set (sorted)
    
    def fit(self, X: ArrayLike, y: ArrayLike) -> "kNNClassifier":
        super().fit(X, y)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X_query: ArrayLike) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X_query: array_like, shape (n_query, n_features)
            Query samples.

        Returns
        -------
        proba: ndarray, shape (n_query, n_classes)
            Probabilities per class (ordered as `classes_`).
        """
        X_train, y_train = self._check_is_fitted()
        if self.classes_ is None:
            raise RuntimeError("Model is not fitted.")
        Xq = _ensure_2d_float(X_query, "X_query")
        if Xq.shape[1] != X_train.shape[1]:
            raise ValueError(f"X_query and training set must have equal amount of features; got {Xq.shape[1]} and {X_train.shape[1]}.")
        
        dist, idx = _neighbors(X_train, Xq, self.n_neighbors, self.metric, self.p)
        w = _weights_from_distances(dist, method=self.weights)

        n_query = X_query.shape[0]
        n_classes = len(self.classes_)
        prob = np.zeros((n_query, n_classes), dtype=float)

        for i in range (n_query):
            neigh_labels = y_train[idx[i]]
            neigh_class_ids = np.searchsorted(self.classes_, neigh_labels)
            counts = np.bincount(neigh_class_ids, weights=w[i], minlength=n_classes)
            total = counts.sum()
            if total == 0:
                prob[i] = 1.0/n_classes
            else:
                prob[i] = counts/total
        
        return prob

    def predict_label(self, X_query: ArrayLike) -> np.ndarray:
        """
        Predict the most probable class.

        Parameters
        ----------
        X_query: array_like, shape (n_queries, n_features)
            Array of query coordinates.
        
        Returns
        -------
        ndarray, shape (n_queries, )
            Predicted label for each query.
        """
        probs = self.predict_proba(X_query)
        best = np.argmax(probs, axis=1)
        return self.classes_[best]
    
    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """
        Accuracy score of predictions.

        Parameters
        ----------
        X: array_like, shape (n_test, n_features)
            Array of test coordinates.
        y: array_like, shape (n_test, )
            Array of test labels.
        
        Returns
        -------
        float
            Accuracy score of predictions.
        """
        from ..processing.postprocessing import accuracy_score
        y_true = _ensure_1d(y, "y")
        y_pred = self.predict_label(X)
        return accuracy_score(y_true, y_pred)


# Regression model.
    
class kNNRegressor(_KNNBase):
    """
    k-Nearest Neighbors regressor.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors to use.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance metric.
    weights : {"uniform", "distance"}, default="uniform"
        Weighting method.
    norm: int, optional.
        Norm for Lp-distance calculation.

    Notes
    -----
    - When `weights="distance"` and a query has any zero-distance neighbors,
      only those neighbors are used (uniformly) to avoid division-by-zero.
    """
    def __init__(self, n_neighbors: int = 5, *, metric: Literal["euclidean", "manhattan"] = "euclidean",
                 weights: Literal["uniform", "distance"] = "uniform", p: Optional[int] = None):
        super().__init__(n_neighbors=n_neighbors, metric=metric, weights=weights, p=p)
    
    def fit(self, X: ArrayLike, y: ArrayLike) -> "kNNRegressor":
        X_arr = _ensure_2d_float(X, "X")
        y_arr = _ensure_1d(y, "y")
        if not np.issubdtype(y_arr.dtype, np.number):
            try:
                y_arr = y_arr.astype(float, copy=False)
            except (ValueError, TypeError) as e:
                raise TypeError("y for KNN regressor must be numeric.") from e
        else:
            y_arr = y_arr.astype(float, copy=False)
        super().fit(X_arr, y_arr) 
        return self

    def predict(self, X_query: ArrayLike) -> np.ndarray:
        """
        Predict regression targets.

        Parameters
        ----------
        X: array_like, shape (n_query, n_features)
            Query samples.

        Returns
        -------
        pred: ndarray, shape (n_query, )
            Predicted value per query (float).
        """
        X_train, y_train = self._check_is_fitted()
        Xq = _ensure_2d_float(X_query, "X_query")
        if Xq.shape[1] != X_train.shape[1]:
            raise ValueError(f"X_query and training set must have equal amount of features; got {Xq.shape[1]} and {X_train.shape[1]}.")
        
        dist, idx = _neighbors(X_train, Xq, self.n_neighbors, self.metric, self.p)
        w = _weights_from_distances(dist, method=self.weights)

        y_neighs = y_train[idx] # y-value of the k neighbors, sorted ascendingly by distance.
        w_sum = w.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_pred = np.divide(np.sum(w*y_neighs, axis=1), w_sum, where = (w_sum!=0))
        zero_weight_rows = (w_sum == 0)
        if np.any(zero_weight_rows):
            y_pred[zero_weight_rows] = np.mean(y_neighs[zero_weight_rows], axis=1)
        return y_pred.astype(float, copy=False)

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """
        Coefficient of determination R^2 of the predictions.
        """
        from ..processing.postprocessing import r2_score
        y_true = _ensure_1d(y, "y")
        if not np.issubdtype(y_true.dtype, np.number):
            try:
                y_true = y_true.astype(float, copy=False)
            except (ValueError, TypeError) as e:
                raise TypeError("y for KNN regressor must be numeric.") from e
        else:
            y_true = y_true.astype(float, copy=False)
        y_pred = self.predict(X)
        return r2_score(y_true, y_pred)



