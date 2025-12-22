"""
Implementation of the Logistic Regression algorithm for binary classification.
"""

from __future__ import annotations
import numpy as np
from typing import Optional, Tuple, Sequence, Callable, List, Union

__all__ = ["LogisticRegression"]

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


def _ensure_1d_int(y: ArrayLike, name: str = "y") -> np.ndarray:
    """
    Ensure input is a 1-dimensional array of integers.
    """
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got {arr.ndim} dimensions.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.issubdtype(arr.dtype, np.integer):
        try:
            arr = arr.astype(int, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be integers.") from e
    else:
        arr = arr.astype(int, copy=False)
    if np.unique(arr).size != 2:
        raise ValueError(f"{name} must contain exactly two unique classes for binary classification.")
    return arr


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid activation function.
    """
    z = np.clip(z, -100, 100) # Prevent overflow
    return 1 / (1 + np.exp(-z))

# Main Class

class LogisticRegression:
    """
    Implement the logistic regression algorithm for binary classification.

    Attributes
    ----------
    fit_intercept: bool, default = True
        Whether to include an intercept term in the model.
    ridge: float, default = 0.0
        L2 regularization strength, must be non-negative.
    weights_ : np.ndarray
        Coefficients of the logistic regression model after fitting.
    """
    def __init__(self, *, fit_intercept: bool = True, ridge: float = 0.0) -> None:
        self.fit_intercept = fit_intercept
        self.ridge = ridge
        if (self.ridge < 0) or (not isinstance(self.ridge, (int, float))):
            raise ValueError("Ridge regularization strength must be a non-negative number.")
        self.weights_: Optional[np.ndarray] = None

    def fit(self, X: ArrayLike, y: ArrayLike, n_epochs: int = 500, tol: float = 1e-6) -> LogisticRegression:
        """
        Fit the logistic regression model to the training data using IRLS (Iteratively Reweighted Least-Squares).
        
        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Training feature matrix.
        y: array_like, shape (n_samples,)
            Training labels (binary: 0 or 1).
        learning_rate: float, default=0.01
            Learning rate for weight updates.
        n_epochs: int, default=500
            Number of epochs for training.
        tol: float, default=1e-6
            Absolute tolerance for convergence.
        
        Returns
        -------
        LogisticRegression
            The fitted LogisticRegression instance.
        """
        X_arr = _ensure_2d_float(X, name="X")
        y_arr = _ensure_1d_int(y, name="y")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Number of samples in X and y must be equal; got {X_arr.shape[0]} and {y_arr.shape[0]}.")
        
        n_samples, n_features = X_arr.shape
        if self.fit_intercept:
            X_arr = np.hstack([np.ones((n_samples, 1)), X_arr]) # Append bias column
            n_features += 1
        self.weights_ = np.zeros(n_features, dtype=float)
        ridge_matrix = np.eye(n_features)
        if self.fit_intercept:
            ridge_matrix[0, 0] = 0 # Do not penalize intercept.
        
        for _ in range (n_epochs):
            prev_weights = self.weights_.copy()

            eta = X_arr @ self.weights_
            pi = _sigmoid(eta)
            W = pi * (1-pi)
            W = np.clip(W, 1e-10, None) # Prevent division by zero
            Xw = X_arr * W[:, None]
            Hessian = X_arr.T @ Xw + 2 * self.ridge * ridge_matrix
            z = eta - (pi - y_arr)/W
            try:
                self.weights_ = np.linalg.solve(Hessian, X_arr.T @ (W*z))
            except np.linalg.LinAlgError as e:
                raise np.linalg.LinAlgError("Hessian is singular; cannot solve for weight updates.") from e
            
            if np.linalg.norm(self.weights_ - prev_weights, ord=np.inf) < tol: # If maximum change is below tolerance, the iteration has converged.
                break

        return self


    def predict_proba(self, X_query: ArrayLike) -> np.ndarray:
        """
        Predict probability estimates for input samples.

        Parameters
        ----------
        X_query : array_like, shape (n_samples, n_features)
            Input data.
        
        Returns
        -------
        numpy.ndarray
            Probability estimates for each input sample.
        """
        if self.weights_ is None:
            raise ValueError("The model has not been trained yet. Call 'fit' before 'predict_proba'.")

        Xq = _ensure_2d_float(X_query, name="X_query")
        if self.fit_intercept:
            Xq = np.hstack([np.ones((Xq.shape[0], 1)), Xq]) # Append bias column
        if Xq.shape[1] != self.weights_.shape[0]:
            raise ValueError(f"Number of features in X_query ({Xq.shape[1]}) does not match the number of features the model was trained on ({self.weights_.shape[0]}).")
        eta = Xq @ self.weights_
        return _sigmoid(eta)


    def predict(self, X_query: ArrayLike, threshold: float = 0.5) -> np.ndarray:
        """
        Predict class labels for input samples.

        Parameters
        ----------
        X_query : array_like, shape (n_samples, n_features)
            Input data.
        
        threshold : float, default=0.5
            Decision threshold for classifying samples.

        Returns
        -------
        numpy.ndarray
            Predicted class labels (0 or 1) for each input sample.
        """
        proba = self.predict_proba(X_query)
        return (proba >= threshold).astype(int)
    

    def score(self, X_query: ArrayLike, y_true: ArrayLike) -> float:
        """
        Prediction accuracy of the model on the provided data.

        Parameters
        ----------
        X_query : array_like, shape (n_samples, n_features)
            Input data.
        y_true : array_like, shape (n_samples,)
            True class labels.
        
        Returns
        -------
        float
            Prediction accuracy of the model.
        """
        from ML_CMOR438.processing.postprocessing import accuracy_score
        y_arr = _ensure_1d_int(y_true, name="y_true")
        y_pred = self.predict(X_query)
        if y_arr.shape[0] != y_pred.shape[0]:
            raise ValueError(f"Number of samples in y_true ({y_arr.shape[0]}) does not match number of predictions ({y_pred.shape[0]}).")

        return accuracy_score(y_arr, y_pred)