"""
Preprocessing utilities for machine learning (NumPy-only).

This module implements common scaling/normalization routines and dataset
splitting helpers using NumPy only, with robust error handling and
NumPy-style docstrings designed to be testable via doctest.

Functions
---------
standardize
    Z-score standardization (feature-wise).
minmax_scale
    Feature-wise min-max scaling to a given range.
maxabs_scale
    Feature-wise scaling by max absolute value.
l2_normalize_rows
    Row-wise L2 normalization (typical for vector inputs).
train_test_split
    Split arrays or matrices into train and test subsets.
train_val_test_split
    Split arrays or matrices into train, validation, and test subsets.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union
import numpy as np

__all__ = [
    'ArrayLike',
    'standardize',
    'minmax_scale',
    'maxabs_scale',
    'l2_normalize_rows',
    'train_test_split',
    'train_val_test_split',
]

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]

# Internal helper functions would go here, followed by the main preprocessing functions.

def _ensure_2d_numeric(X: ArrayLike, name: str = "X") -> np.ndarray:
    """
    Ensure input is a numeric 2D Numpy array.
    """
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Input {name} must have two dimensions; got {arr.ndim} dimensions.")
    if not np.issubdtype(arr.dtype, np.number):
        # Try converting to float explicitly to catch strings/objects.
        try:
            arr = arr.astype(float, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be numeric.") from e
    else:
        arr = arr.astype(float, copy=False)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return arr


def _ensure_1d_vector(y: Optional[ArrayLike], name: str = "y") -> Optional[np.ndarray]:
    """
    Ensure input is a numeric 1D Numpy array or None.
    """
    if y is None:
        return y
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"Input {name} must be one-dimensional; got {arr.ndim} dimensions.")
    if not np.issubdtype(arr.dtype, np.number):
        try:
            arr = arr.astype(float, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be numeric.") from e
    else:
        arr = arr.astype(float, copy=False)
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return arr


def _check_Xy_shapes(X: np.ndarray, y: Optional[np.ndarray]) -> None:
    if len(y) != X.shape[0]:
        raise ValueError(f"X and y have incompatible shapes: X.shape={X.shape}, y.shape={y.shape}.")
    

def _rng_from_seed(seed: Optional[int]) -> np.random.Generator:
    """
    Create a NumPy random Generator from an optional seed.
    """
    if seed is None:
        return np.random.default_rng()
    if not isinstance(seed, (int, np.integer)):
        raise TypeError(f"Seed must be an integer or None; got {type(seed)}.")
    return np.random.default_rng(seed)


# Scaling / Normalization Methods

def standardize(X: ArrayLike, *, with_mean: bool = True, with_std: bool = True, 
                ddof: int = 0, return_params: bool = True) -> np.ndarray:
    """
    Z-score standardization (feature-wise).

    Each feature column is transformed to `(X - mean) / std` when enabled.
    Columns with zero variance are left as is when `with_std=True`.

    Parameters
    ----------
    X: array_like, shape (n_samples, n_features)
        Input data to standardize.
    with_mean: bool, default = True
        If true, center the data before scaling.
    with_std: bool, default = True
        If true, scale the data to unit variance (columns with zero variance are left as is).
    ddof: int, default = 0
        Degrees of freedom for standard deviation calculation.
    return_params: bool, default = True
        If true, return the means and stds used for scaling.
    
    Returns
    -------
    X_out: np.ndarray, shape (n_samples, n_features)
        The standardized data.
    params : dict, optional
        Only if `return_params=True`. Contains:
        - 'mean': ndarray of shape (n_features,)
        - 'scale': ndarray of shape (n_features,)
    
    Raises
    ------
    ValueError
        If input is not 2D or empty.
    TypeError
        If input contains non-numeric elements.
    """
    X_arr = _ensure_2d_numeric(X, "X")
    mean = X_arr.mean(axis=0) if with_mean else np.zeros(X_arr.shape[1], dtype=float)
    Xc = X_arr - mean

    if with_std:
        std = Xc.std(axis=0, ddof=ddof)
        scale = std.copy()
        scale[scale == 0] = 1.0
        Xs = Xc / scale
    else:
        scale = np.ones(X_arr.shape[1], dtype=float)
        Xs = Xc
    
    if return_params:
        return Xs, {'mean': mean, 'scale': scale}
    return Xs


def minmaxscale(X: ArrayLike, *, feature_range: Tuple[float, float] = (0.0, 1.0), 
                return_params: bool = False) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    Scales features to a specified range [min, max] (feature-wise).

    Parameters
    ----------
    X: array_like, shape (n_samples, n_features)
        Input data to scale.
    feature_range: tuple (min, max), default = (0.0, 1.0)
        Desired value range for transformed data. Must satisfy min < max.
    return_params: bool, default = False
        If true, returns an additional dict with min and scale.
    
    Returns
    -------
    X_out: np.ndarray, shape (n_samples, n_features)
        The min-max scaled data.
    params: dict, optional
        Only if 'return_params = True'. Contains:
        - "min": ndarray of shape (n_features,)
        - "scale": ndarray of shape (n_features,)
        - "feature_range": tuple (min, max)
    
    Raises
    ------
    ValueError
        If input is not 2D or empty, or if the feature_range tuple is invalid.
    TypeError
        If input contains non-numeric elements.
    """
    X_arr = _ensure_2d_numeric(X, "X")
    if not (isinstance(feature_range, tuple) 
            and (len(feature_range) == 2) 
            and all(isinstance(v, (int, float)) for v in feature_range)):
        raise ValueError("feature_range must be a tuple of two numeric values (min, max).")
    min_val, max_val = float(feature_range[0]), float(feature_range[1])
    if min_val >= max_val:
        raise ValueError("feature_range min must be strictly less than max.")
    
    Xmin = X_arr.min(axis=0)
    Xmax = X_arr.max(axis=0)
    range_ = Xmax - Xmin
    scale = range_.copy()
    scale[scale == 0] = 1.0

    X01 = (X_arr - Xmin) / scale
    Xs = X01 * (max_val - min_val) + min_val
    if return_params:
        return Xs, {"min": Xmin, "scale":scale, "feature_range": (min_val, max_val)}
    return Xs


def maxabs_scale(X: ArrayLike, *, return_params: bool = False
                 ) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    Scales the input by the maximum absolute value (feature-wise).

    Parameters
    ----------
    X: array_like, shape (n_samples, n_features)
        Input data to be scaled.
    return_params: bool, default = False
        If true, returns additional dict with key "scale" (= max abs value per feature, 0 replaced by 1)
    
    Returns
    -------
    X_out: np.ndarray, shape (n_samples, n_features)
        The maximum absolute value-scaled data.
    params: dict, optional.
        Only if "return_params = True". Contains:
        - scale: ndarray of shape (n_features,)
    
    Raises
    ------
    ValueError
        If input is not 2D or empty.
    TypeError
        If input contains non-numeric elements.
    """
    X_arr = _ensure_2d_numeric(X)
    maxabs = np.max(np.abs(X), axis=0)
    scale = maxabs.copy()
    scale[scale == 0.0] = 1.0

    Xs = X_arr / scale
    if return_params:
        return Xs, {"scale": scale}
    return Xs



