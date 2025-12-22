"""
Implemention of ensemble methods for supervised learning using bootstrapping.

TODO: Add Gradient-Boosting Methods.
"""

from __future__ import annotations
from typing import Tuple, Optional, Sequence, List, Callable, Union
import numpy as np

__all__ = ["Ensemble"]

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


def _ensure_1d(y: ArrayLike, name: str = "y") -> np.ndarray:
    """
    Ensure input data is 1-dimensional with numeric elements only.
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got {y_arr.ndim} dimensions.")
    if y_arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    return y_arr


def _bootstrap(n_samples: int, n_bootstrap: int, random_state: Optional[int] = None) -> List[np.ndarray]:
    """
    Generate bootstrap samples of indices.

    Parameters
    ----------
    n_samples: int
        Number of samples in the original dataset.
    n_bootstrap: int
        Number of bootstrap samples to generate.
    random_state: int, optional
        Seed for random number generator.

    Returns
    -------
    bootstrap_indices: List of ndarray
        List containing arrays of indices for each bootstrap sample.
    """
    if n_samples <= 0 or not isinstance(n_samples, (int, np.integer)):
        raise ValueError(f"n_samples must be a positive integer; got {n_samples}.")
    if n_bootstrap <= 0 or not isinstance(n_bootstrap, (int, np.integer)):
        raise ValueError(f"n_bootstrap must be a positive integer; got {n_bootstrap}.")
    if random_state is not None:
        if not isinstance(random_state, (int, np.integer)):
            raise ValueError(f"random_state must be an integer; got {random_state}.")
        
    rng = np.random.default_rng(random_state)
    bootstrap_indices = [rng.integers(0, n_samples, size=n_samples) for _ in range(n_bootstrap)]
    return bootstrap_indices


def _voting(predictions: List[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """
    Perform majority voting on predictions from multiple classifiers.

    Parameters
    ----------
    predictions: List of ndarray, shape (n_classifiers, n_samples)
        Predictions from each classifier.
    weights: Sequence[float], optional
        Weights for each classifier's vote.

    Returns
    -------
    final_predictions: ndarray, shape (n_samples,)
        Final predicted class labels after voting.
    """
    predictions_arr = np.vstack(predictions)
    n_classifiers, n_samples = predictions_arr.shape

    final_predictions = np.empty(n_samples, dtype=predictions_arr.dtype)
    for i in range(n_samples):
        unique_classes = np.unique(predictions_arr[:, i])
        weighted_counts = np.zeros_like(unique_classes, dtype=float)
        for j, cls in enumerate(unique_classes):
            weighted_counts[j] = np.sum(weights[predictions_arr[:, i] == cls])
        final_predictions[i] = unique_classes[np.argmax(weighted_counts)]

    return final_predictions


def _regression_predict(predictions: List[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """
    Perform weighted averaging on predictions from multiple regressors.

    Parameters
    ----------
    predictions: List of ndarray, shape (n_regressors, n_samples)
        Predictions from each regressor.
    weights: List of float, optional
        Weights for each regressor's prediction.

    Returns
    -------
    final_predictions: ndarray, shape (n_samples,)
        Final predicted values after averaging.
    """
    predictions_arr = np.vstack(predictions)
    n_regressors, n_samples = predictions_arr.shape

    weighted_sum = np.dot(weights, predictions_arr)
    total_weight = np.sum(weights)
    final_predictions = weighted_sum / total_weight

    return final_predictions


# Main class

class Ensemble:
    """
    Ensemble method for supervised learning using bootstrapping.

    Attributes
    ----------
    algorithm: Callable
        Base learning algorithm to use in the ensemble. Must have .fit() and .predict() methods.
    task: {"Regression", "Classification"}
        Type of supervised learning task.
    n_estimators: int
        Number of base estimators in the ensemble.
    random_state: Optional[int]
        Seed for random number generator.
    estimators_: List
        List of fitted base estimators.
    """
    def __init__(self, algorithm: Callable, task: str, n_estimators: int = 10, random_state: Optional[int] = None):
        if task not in {"Regression", "Classification"}:
            raise ValueError(f"task must be either 'Regression' or 'Classification'; got {task}.")
        if n_estimators <= 0 or not isinstance(n_estimators, int):
            raise ValueError(f"n_estimators must be a positive integer; got {n_estimators}.")
        self.algorithm = algorithm
        self.task = task
        self.n_estimators = n_estimators
        self.random_state = random_state

        self.estimators_: List = []
    

    def fit(self, X: ArrayLike, y: ArrayLike) -> Ensemble:
        """
        Fit the ensemble model to the data.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Input data.
        y: array_like, shape (n_samples,)
            Target values.
        
        Returns
        -------
        self: Ensemble
            Fitted Ensemble instance.
        """
        import copy

        X_arr = _ensure_2d_numeric(X, name="X")
        y_arr = _ensure_1d(y, name="y")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("Number of samples in X and y must be equal.")
        
        self.estimators_ = []
        n_samples = X_arr.shape[0]
        bootstrap_indices = _bootstrap(n_samples, self.n_estimators, self.random_state)

        for i in range (self.n_estimators):
            estimator = copy.deepcopy(self.algorithm)
            estimator.fit(X_arr[bootstrap_indices[i]], y_arr[bootstrap_indices[i]])
            self.estimators_.append(estimator)
        
        return self


    def predict(self, X_query: ArrayLike, weights: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Predict using the ensemble model.

        Parameters
        ----------
        X: array_like, shape (n_query, n_features)
            Input data.
        weights: ndarray, shape (n_estimators,), optional.
            Weights for each estimator in the ensemble.

        Returns
        -------
        predictions: ndarray, shape (n_query,)
            Predicted values or class labels.
        """
        if not self.estimators_:
            raise ValueError("The ensemble model has not been fitted yet. Please call 'fit' before 'predict'.")
        if weights is None:
            weights = np.ones(self.n_estimators)
        else:
            weights = _ensure_1d(weights, name="weights").astype(float)
            if weights.shape[0] != self.n_estimators:
                raise ValueError("Length of weights must match number of classifiers.")
            if np.any(weights < 0):
                raise ValueError("Weights must be non-negative.")
            if np.sum(weights) == 0:
                raise ValueError("At least one weight must be positive.")


        X_query_arr = _ensure_2d_numeric(X_query, name="X_query")
        predictions = []

        for estimator in self.estimators_:
            pred = np.asarray(estimator.predict(X_query_arr)).ravel() # Ensure 1D array
            predictions.append(pred)
        
        if self.task == "Classification": # Use Voting for Classification tasks
            final_predictions = _voting(predictions, weights)
        else: # Use Weighted Average for Regression tasks
            final_predictions = _regression_predict(predictions, weights)
        
        return final_predictions

    
    def score(self, X_query: ArrayLike, y_true: ArrayLike, weights: Optional[np.ndarray] = None) -> float:
        """
        Evaluate the ensemble model.

        Parameters
        ----------
        X: array_like, shape (n_query, n_features)
            Input data.
        y_true: array_like, shape (n_query,)
            True target values.
        weights: ndarray, shape (n_estimators,)
            Weights for each estimator in the ensemble.
        
        Returns
        -------
        score: float
            Accuracy for classification or R^2 score for regression.
        """
        from ML_CMOR438.processing.postprocessing import accuracy_score, r2_score
        X_query_arr = _ensure_2d_numeric(X_query, name="X_query")
        y_true_arr = _ensure_1d(y_true, name="y_true")
        if X_query_arr.shape[0] != y_true_arr.shape[0]:
            raise ValueError("Number of samples in X_query and y_true must be equal.")
        
        y_pred = self.predict(X_query_arr, weights)

        if self.task == "Classification":
            return accuracy_score(y_true_arr, y_pred)
        else: # Regression
            return r2_score(y_true_arr, y_pred)
