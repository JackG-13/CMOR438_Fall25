"""
Implementation of the Linear Regression algorithm.
"""

from __future__ import annotations
from typing import Union, Sequence, Callable, Tuple, List, Optional

import numpy as np

__all__ = ["LinearRegression", "RidgeRegression"]

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]

# Helper functions

def _ensure_2d_float(X: ArrayLike, name: str = "X") -> np.ndarray:
    """
    Ensure input is a 2-dimensional array of numeric values.
    """
    X_arr = np.asarray(X)
    if X_arr.ndim != 2:
        raise ValueError(f"{name} must be 2-dimensional; got {X_arr.ndim} dimensions.")
    if X_arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.issubdtype(X_arr.dtype, np.number):
        try:
            X_arr = X_arr.astype(float, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be numeric.") from e
    else:
        X_arr = X_arr.astype(float, copy=False)
    return X_arr


def _ensure_1d_float(y: ArrayLike, name: str = "y") -> np.ndarray:
    """
    Ensure input is a 1-dimensional array of numeric values.
    """
    y_arr = np.asarray(y)
    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr.ravel()
    if y_arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got {y_arr.ndim} dimensions.")
    if y_arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.issubdtype(y_arr.dtype, np.number):
        try:
            y_arr = y_arr.astype(float, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be numeric.") from e
    else:
        y_arr = y_arr.astype(float, copy=False)
    return y_arr


# Main Class

class LinearRegression:
    """
    Implementation of the Linear Regression algorithm.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to include an intercept term in the model.
    ridge: float, default = 0.
        Ridge regression regularization strength. If zero, no regularization is applied.
    
    Attributes
    ----------
    coefficients_ : np.ndarray, shape (n_features,) or (n_features + 1,)
        The learned coefficients of the linear regression model. If `fit_intercept` is True, the first element corresponds to the intercept term.
    """
    def __init__(self, *, fit_intercept: bool = True, ridge: float = 0) -> None:
        self.fit_intercept = fit_intercept
        self.ridge = ridge
        if (self.ridge < 0) or (not isinstance(self.ridge, (int, float))):
            raise ValueError("Ridge regularization strength must be a non-negative number.")
        
        self.coefficients_: Optional[np.ndarray] = None
    

    def fit(self, X: ArrayLike, y: ArrayLike) -> LinearRegression:
        """
        Fit the linear regression model to the provided data.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Training data.
        y: array_like, shape (n_samples, )
            Target values.
        
        Returns
        -------
        LinearRegression
            The fitted LinearRegression instance.
        """
        X_arr = _ensure_2d_float(X, name="X")
        y_arr = _ensure_1d_float(y, name="y")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Number of samples in X and y must be the same; got {X_arr.shape[0]} and {y_arr.shape[0]} respectively.")
        
        if self.fit_intercept:
            X_arr = np.hstack((np.ones((X_arr.shape[0], 1)), X_arr))
        
        I = np.eye(X_arr.shape[1]) # Identity matrix for ridge regularization
        if self.fit_intercept:
            I[0, 0] = 0 # Ridge regression DOES NOT penalize intercept term.
        A = X_arr.T @ X_arr + self.ridge * I
        if np.linalg.matrix_rank(A) < A.shape[0]:
            raise ValueError("The feature matrix X is singular and cannot be inverted. Consider using Ridge regression with a positive regularization strength.")
        self.coefficients_ = np.linalg.solve(A, X_arr.T @ y_arr)
        return self
    

    def predict(self, X_query: ArrayLike) -> np.ndarray:
        """
        Predict target values for the provided input data.

        Parameters
        ----------
        X_query : array_like, shape (n_samples, n_features)
            Input data.

        Returns
        -------
        numpy.ndarray
            Predicted target values for each input sample.
        """
        if self.coefficients_ is None:
            raise ValueError("The model has not been trained yet. Call 'fit' before 'predict'.")

        Xq = _ensure_2d_float(X_query, name="X_query")
        if Xq.shape[1] != (self.coefficients_.shape[0] - int(self.fit_intercept)):
            raise ValueError(f"Number of features in X_query ({Xq.shape[1]}) does not match the number of features the model was trained on ({self.coefficients_.shape[0] - int(self.fit_intercept)}).")
        if self.fit_intercept:
            Xq = np.hstack((np.ones((Xq.shape[0], 1)), Xq))
        
        predictions = Xq @ self.coefficients_
        return predictions


    def score(self, X_query: ArrayLike, y_true: ArrayLike) -> float:
        """
        Compute the R^2 score of the model on the provided data.

        Parameters
        ----------
        X_query : array_like, shape (n_samples, n_features)
            Input data.
        
        y_true : array_like, shape (n_samples,)
            True target values.

        Returns
        -------
        float
            The R^2 score of the model.
        """
        from ML_CMOR438.processing.postprocessing import r2_score
        y_arr = _ensure_1d_float(y_true, name="y_true")
        y_pred = self.predict(X_query)
        if y_arr.shape[0] != y_pred.shape[0]:
            raise ValueError(f"Number of samples in y_true ({y_arr.shape[0]}) does not match number of predictions ({y_pred.shape[0]}).")
        
        return r2_score(y_arr, y_pred)


# Ridge Regression subclass

class RidgeRegression(LinearRegression):
    """
    Implementation of Ridge Regression, a subclass of Linear Regression with L2 regularization.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to include an intercept term in the model.
    ridge: float, default = 1.0
        Ridge regression regularization strength.
    
    Attributes
    ----------
    coefficients_ : np.ndarray, shape (n_features,) or (n_features + 1,)
        The learned coefficients of the ridge regression model. If `fit_intercept` is True, the first element corresponds to the intercept term.
    """
    def __init__(self, *, fit_intercept: bool = True, ridge: float = 1.0) -> None:
        super().__init__(fit_intercept=fit_intercept, ridge=ridge)
        self.coefficients_: Optional[np.ndarray] = None
    
    # Other methods are inherited from the LinearRegression parent class.