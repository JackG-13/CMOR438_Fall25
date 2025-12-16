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


def minmax_scale(X: ArrayLike, *, feature_range: Tuple[float, float] = (0.0, 1.0), 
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
    X_arr = _ensure_2d_numeric(X, "X")
    maxabs = np.max(np.abs(X), axis=0)
    scale = maxabs.copy()
    scale[scale == 0.0] = 1.0

    Xs = X_arr / scale
    if return_params:
        return Xs, {"scale": scale}
    return Xs


def l2_normalize_rows(X: ArrayLike, *, eps: float = 1e-12, return_params: bool = False
                      ) -> Union[np.ndarray, Tuple[np.ndarray, dict]]:
    """
    Row-wise L2 normalization.

    Each row vector is scaled by the unit L2 norm: x / max(||x||_2, eps)

    Parameters
    ----------
    X: array_like, shape (n_samples, n_features)
        Input data to be normalized.
    eps: float, default = 1e-12
        Small constant to avoid division by zero.
    return_params: bool, default = False
        If true, returns additional dict with key "scale" (= L2 norms per row before scaling)
    
    Returns
    -------
    X_out: np.ndarray, shape (n_samples, n_features)
        The row-wise L2 normalized data.
    params: dict, optional
        Only if "return_params = True". Contains:
        - norms: ndarray of shape (n_samples,)
    
    Raises
    ------
    ValueError
        If input is not 2D or empty, or if epsilon is invalid.
    TypeError
        If input contains non-numeric elements.
    """
    if eps <= 0:
        raise ValueError("Epsilon must be a positive value.")
    X_arr = _ensure_2d_numeric(X, "X")
    l2_norms = np.linalg.norm(X_arr, axis=1)
    scale = np.maximum(l2_norms, eps)
    Xs = X_arr / scale[:, None]

    if return_params:
        return Xs, {"scale": scale}
    return Xs


# Data Splitting Methods

def _stratified_sampling(y: np.ndarray, *, test_size: float, rng: np.random.Generator
                         ) -> Tuple[np.ndarray, np.ndarray]:
    """
    For classification tasks, return the train/test indices using class-wise proportional sampling.

    Parameters
    ----------
    y: np.ndarray, shape (n_samples, )
        1D array of input labels.
    test_size: float
        Proportional of dataset to include in the test set.
    rng: np.random.Generator
        Random number generator for reproducibility.
    
    Returns
    -------
    train_indices: np.ndarray
        Indices for the training set.
    test_indices: np.ndarray
        Indices for the test set.
    
    Raises
    ------
    ValueError
        If y is empty or test_size is invalid.
    """
    if y.size == 0:
        raise ValueError("Input y must be non-empty.")
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be a float in range (0.0, 1.0).")
    
    classes, y_indices = np.unique(y, return_inverse = True)
    train_idx = []
    test_idx = []
    for cls in range(len(classes)):
        cls_indices = np.flatnonzero(y_indices == cls)
        rng.shuffle(cls_indices)
        n_test = max(1, int(round(len(cls_indices)*test_size))) if len(classes) > 1 else int(round(test_size*len(cls_indices)))
        # If there are multiple classes, ensure at least one sample per class in test set.
        n_test = min(n_test, len(cls_indices)-1) if len(cls_indices) > 1 else n_test
        test_idx.append(cls_indices[:n_test])
        train_idx.append(cls_indices[n_test:])
    return np.concatenate(train_idx), np.concatenate(test_idx)



def train_test_split(X: ArrayLike, y: Optional[ArrayLike] = None, *, test_size: float = 0.2, 
                     shuffle: bool = True, stratify: Optional[ArrayLike] = None,
                     random_state: Optional[int] = None
                     ) -> Union[
                         Tuple[np.ndarray, np.ndarray], 
                        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
                    ]:
    """
    Splits arrays into random train and test subsets.

    Parameters
    ----------
    X: array_like, shape (n_samples, n_features)
        Input data to be split.
    y: array_like, shape (n_samples, ), optional
        Target vector. If provided, is split in the same way as X.
    test_size: float, default = 0.2
        Proportion of the dataset to include in the test set (0.0 < test_size < 1.0).
    shuffle: bool, default = True
        If true, shuffles the data before splitting (ignored if stratify = True).
    stratify: array_like, optional, default = None
        If provided, data is split in a stratified version using these labels.
        Must be 1D have length n_samples.
    random_state: int, optional
        Seed for the random number generator for reproducibility.

    Returns
    -------
    X_train, X_test: np.ndarray
        Split the feature matrix.
    y_train, y_test: np.ndarray, optional
        Split the target vector, returned only if 'y' is provided.
    
    Raises
    ------
    ValueError
        If input shapes are invalid, or if test_size is invalid, or if stratify labels are invalid.
    TypeError
        If input contains non-numeric elements, or if random_state is not an integer or None.
    """
    X_arr = _ensure_2d_numeric(X, "X")
    y_arr = _ensure_1d_vector(y, "y") if y is not None else y
    _check_Xy_shapes(X_arr, y_arr)

    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be a float in range (0.0, 1.0).")

    n = X_arr.shape[0]
    rng = _rng_from_seed(random_state)

    if stratify is not None:
        strat = _ensure_1d_vector(stratify, "stratify")
        if len(strat) != n:
            raise ValueError("The length of stratify must equal n_samples.")
        train_idx, test_idx = _stratified_sampling(strat, test_size = test_size, rng = rng)
    else:
        indices = np.arange(n)
        if shuffle:
            rng.shuffle(indices)
        n_test = int(round(test_size * n))
        n_test = min(max(n_test, 1), n-1) if n > 1 else n_test
        train_idx = indices[n_test:]
        test_idx = indices[:n_test]
    
    X_train = X_arr[train_idx]
    X_test = X_arr[test_idx]
    if y is not None:
        y_train = y_arr[train_idx]
        y_test = y_arr[test_idx]
        return X_train, X_test, y_train, y_test
    return X_train, X_test


def train_val_test_split(X: ArrayLike, y: Optional[ArrayLike] = None, *, test_size: float = 0.2, 
                     val_size: float = 0.1, shuffle: bool = True, 
                     stratify: Optional[ArrayLike] = None, random_state: Optional[int] = None
                     ) -> Union[
                         Tuple[np.ndarray, np.ndarray, np.ndarray], 
                        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
                    ]:
    """
    Splits arrays into random train and test subsets.

    Parameters
    ----------
    X: array_like, shape (n_samples, n_features)
        Input data to be split.
    y: array_like, shape (n_samples, ), optional
        Target vector. If provided, is split in the same way as X.
    test_size: float, default = 0.2
        Proportion of the dataset to include in the test set (0.0 < test_size < 1.0).
    val_size: float, default = 0.1
        Proportion of the dataset to include in the validation set (0.0 < val_size < 1.0).
    shuffle: bool, default = True
        If true, shuffles the data before splitting (ignored if stratify = True).
    stratify: array_like, optional, default = None
        If provided, data is split in a stratified version using these labels.
        Must be 1D have length n_samples.
    random_state: int, optional
        Seed for the random number generator for reproducibility.

    Returns
    -------
    X_train, X_val, X_test: np.ndarray
        Split the feature matrix.
    y_train, y_val, y_test: np.ndarray, optional
        Split the target vector, returned only if 'y' is provided.
    
    Raises
    ------
    ValueError
        If input shapes are invalid, or if test_size is invalid, or if stratify labels are invalid.
    TypeError
        If input contains non-numeric elements, or if random_state is not an integer or None.
    """
    if not ((0.0 < test_size < 1.0) and (0.0 < val_size < 1.0) and (0.0 < test_size + val_size < 1.0)):
        raise ValueError("test_size, val_size, and test_size+val_size must be in range (0.0, 1.0).")
    
    X_arr = _ensure_2d_numeric(X, "X")
    y_arr = _ensure_1d_vector(y, "y")
    _check_Xy_shapes(X_arr, y_arr)

    n = X_arr.shape[0]
    rng = _rng_from_seed(random_state)

    def _bounded_count(k: int, prop: float) -> int:
        # Helper function to generate the size of the test/validation sets. The sets are non-empty if possible.
        c = int(round(k*prop))
        if k <= 1:
            return 0 if c < k else 1
        return min(max(c, 1), k - 1)

    val_prop_remaining = val_size / (1 - test_size)

    if stratify is not None:
        strat = _ensure_1d_vector(stratify, "stratify")
        if len(strat) != n:
            raise ValueError("The length of stratify must equal n_samples.")
        classes, y_idx = np.unique(strat, return_inverse = True)
        train_idx_parts, val_idx_parts, test_idx_parts = [], [], []

        for cls in range (len(classes)):
            cls_indices = np.flatnonzero(y_idx == cls)
            rng.shuffle(cls_indices)

            n_test_c = _bounded_count(len(cls_indices), test_size)
            test_c = cls_indices[:n_test_c]
            remaining_c = cls_indices[:n_test_c]

            n_val_c = _bounded_count(len(remaining_c), val_prop_remaining)
            val_c = remaining_c[:n_val_c]
            train_c = remaining_c[n_val_c:]

            train_idx_parts.append(train_c)
            val_idx_parts.append(val_c)
            test_idx_parts.append(test_c)
        
        train_idx = np.concatenate(train_idx_parts) if train_idx_parts else np.array([], dtype=int)
        val_idx = np.concatenate(val_idx_parts) if val_idx_parts else np.array([], dtype=int)
        test_idx = np.concatenate(test_idx_parts) if test_idx_parts else np.array([], dtype=int)
        rng.shuffle(train_idx)
        rng.shuffle(val_idx)
        rng.shuffle(test_idx)

    else:
        indices = np.arange(n)
        if shuffle:
            rng.shuffle(indices)

        n_test = _bounded_count(n, test_size)
        test_idx = indices[:n_test]
        remaining = indices[n_test:]

        n_val = _bounded_count(len(remaining), val_prop_remaining)
        val_idx = remaining[:n_val]
        train_idx = remaining[n_val:]

    X_train, X_val, X_test = X_arr[train_idx], X_arr[val_idx], X_arr[test_idx]
    if y is not None:
        y_train, y_val, y_test = y_arr[train_idx], y_arr[val_idx], y_arr[test_idx]
        return X_train, X_val, X_test, y_train, y_val, y_test
    return X_train, X_val, X_test