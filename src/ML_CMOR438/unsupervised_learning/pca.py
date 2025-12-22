"""
Principal Component Analysis algorithm implementation.
"""

from __future__ import annotations
from typing import Literal, Optional, Tuple, Union, Sequence

import numpy as np

__all__ = ["PCA"]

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

# PCA Algorithm Implementation

class PCA():
    def __init__(self, *, n_components: Optional[int] = None) -> None:
        self._X: Optional[np.ndarray] = None
        self._components: Optional[np.ndarray] = None
        self._explained_variance_ratio: Optional[np.ndarray] = None # Same attribute as in sklearn.
        self._singular_values: Optional[np.ndarray] = None # Singular values are the 2-norm of the components.
        self.n_components = n_components
        if (self.n_components is not None):
            if (self.n_components <= 0) or (not isinstance(n_components, int)):
                raise ValueError(f"n_components must be a positive integer or None; got {n_components}.")

    def fit(self, X: ArrayLike) -> "PCA":
        """
        Fit the PCA model to the data X.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Input data to fit the PCA model.
        
        Returns
        -------
        self: PCA
            The fitted PCA instance.
        """
        self._X = _ensure_2d_float(X)
        self._X = self._X - np.mean(self._X, axis=0)  # Center the data
        if self.n_components is None:
            self.n_components = self._X.shape[1]
        if self.n_components > self._X.shape[1]:
            raise ValueError(f"n_components cannot be greater than the number of features ({self._X.shape[1]}); got {self.n_components}.")
        U, sigma, Vt = np.linalg.svd(self._X, full_matrices=False)
        self._components = Vt.T[:, :self.n_components]
        self._explained_variance_ratio = ((sigma ** 2) / sum(sigma**2))[:self.n_components]
        self._singular_values = sigma[:self.n_components]
        return self
    
    def transform(self, X: ArrayLike) -> np.ndarray:
        """
        Transform the data X into the principal component space.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Input data to transform.
        
        Returns
        -------
        X_pca: ndarray, shape (n_samples, n_components)
            The input data transformed into the principal component space.
        """
        X_arr = _ensure_2d_float(X)
        if self._components is None:
            raise ValueError("PCA model has not been fitted yet. Call 'fit' before 'transform'.")
        if X_arr.shape[1] != self._X.shape[1]:
            raise ValueError(f"Input data must have the same number of features as the fitted data ({self._X.shape[1]}); got {X_arr.shape[1]}.")
        X_pca = X_arr @ self._components
        return X_pca
    
    def fit_transform(self, X: ArrayLike) -> np.ndarray:
        """
        Fit the PCA model to the data X and return the transformed data.
        Equivalent to the fit_transform() method from sklearn's PCA module.

        Parameters
        ----------
        X: array_like, shape (n_samples, n_features)
            Input data to fit the PCA model.
        
        Returns
        -------
        X_pca: ndarray, shape (n_samples, n_components)
            The input data transformed into the principal component space.
        """
        self.fit(X)
        return self.transform(X)

  