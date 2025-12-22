"""
Post-training evaluation metrics for classification and regression.

This module provides performance metrics with robust validation and NumPy-style
docstrings suitable for doctest and pytest. Functions are intentionally
scikit-learn-like but rely only on NumPy.

Classification
--------------
accuracy_score
precision_score
recall_score
f1_score
confusion_matrix
roc_auc_score          (binary only)
log_loss               (binary or multiclass)

Regression
----------
mse
rmse
mae
r2_score
"""

from __future__ import annotations
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    'accuracy_score',
    'precision_score',
    'recall_score',
    'f1_score',
    'confusion_matrix',
    'roc_auc_score',
    'log_loss',
    'mse',
    'rmse',
    'mae',
    'r2_score',
]

ArrayLike = Union[np.ndarray, Sequence]
NumArrayLike = Union[np.ndarray, Sequence[float], Sequence[int]]

# Validation Helper Functions

def _ensure_1d(y: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D; got {arr.ndim} dimensions.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return arr


def _ensure_1d_numeric(y: NumArrayLike, name: str) -> np.ndarray:
    arr = _ensure_1d(y, name=name)
    if not np.issubdtype(arr.dtype, np.number):
        try:
            arr = arr.astype(float, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"{name} must only contain numeric elements.") from e
    else:
        arr = arr.astype(float, copy=False)
    return arr


def _validate_pair(y_true: ArrayLike, y_pred: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    yt = _ensure_1d(y_true, "y_true")
    yp = _ensure_1d(y_pred, "y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"y_true and y_pred must have equal lengths; got {yt.shape[0]} and {yp.shape[0]}.")
    return yt, yp


def _validate_probs(y_true: ArrayLike, y_prob: ArrayLike) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Validate probabilities for log_loss/roc_auc.

    Supports:
    - Binary: y_prob shape (n,) or (n, 2) (prob of class 1 or [p0, p1]).
    - Multiclass: y_prob shape (n, K).

    Returns
    -------
    y_true_labels : np.ndarray, 1-dimensional with shape (n,)
    probs : np.ndarray, 2-dimensional with shape (n, K)
    K : int
    """
    yt = _ensure_1d_numeric(y_true, "y_true")
    probs = np.asarray(y_prob)
    if probs.ndim == 1:
        probs = _ensure_1d_numeric(probs, "y_prob")
        if probs.shape[0] != yt.shape[0]:
            raise ValueError("For binary probabilities, y_true and y_prob must have equal lengths.")
        probs = np.stack([1-probs, probs], axis=1) # Assume provided probabailities correspond to the positive label.
        K = 2
    if probs.ndim == 2:
        if probs.shape[0] != yt.shape[0]:
            raise ValueError(f"y_true and y_prob must have equal lengths; got {yt.shape[0]} and {probs.shape[0]}.")
        probs = probs.astype(float)
        K = probs.shape[1]
    else:
        raise ValueError(f"y_prob must be 1D or 2D; got {probs.ndim} dimensions.")
    return yt, probs, K


# Classification Metrics

def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """
    Classification accuracy score.

    Parameters
    ----------
    y_true: array_like, shape (n_samples, )
        Array of true labels.
    y_pred: array_like, shape (n_samples, )
        Array of predicted labels.
    
    Returns
    -------
    accuracy: float
        Fraction of correct predictions, within [0, 1].
    """
    yt, yp = _validate_pair(y_true, y_pred)
    return float(np.mean(yt == yp))


def _per_class_counts(y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[Sequence]=None):
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    L = len(labels)
    label_to_idx = {label:i for i, label in enumerate(labels)}
    y_true_idx = np.array([label_to_idx.get(label, -1) for label in y_true])
    y_pred_idx = np.array([label_to_idx.get(label, -1) for label in y_pred])

    conf_matrix = np.zeros((L,L), dtype=int)
    for true, pred in zip(y_true_idx, y_pred_idx):
        if true == -1 or pred == -1:
            continue # Labels outside the provided "labels" are ignored.
        conf_matrix[true, pred] += 1
    
    tp = np.diag(conf_matrix).astype(float)
    fp = conf_matrix.sum(axis=0) - tp
    fn = conf_matrix.sum(axis=1) - tp
    return tp, fp, fn, labels, conf_matrix


def precision_score(y_true: ArrayLike, y_pred: ArrayLike, *, average: Optional[str] = "binary", 
                    labels: Optional[Sequence] = None) -> Union[float, np.ndarray]:
    """
    Classification precision score, TP/(TP+FP).

    Parameters
    ----------
    y_true: array_like, shape (n_samples, )
        Array of true labels.
    y_pred: array_like, shape (n_samples, )
        Array of predicted labels.
    average: {"binary", "micro", "macro", None}, default = "binary"
        - "binary": treat the positive class as the greater of the two unique labels.
        - "macro": unweighted mean of per-class precision.
        - "micro": global TP / (TP + FP).
        - None: return per-class array (aligned with `labels` or sorted unique labels).
    labels: sequence, optional
        Class labels (inferred from data if unprovided).

    Returns
    -------
    float or ndarray
        precision scores of according to averaging method.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    
    if average == "binary":
        labels = np.unique(np.concatenate([yt, yp]))
        if labels.size != 2:
            raise ValueError("Binary average requires two distinct labels.")
        pos_label = np.max(labels)
        tp = np.sum((yt == pos_label) & (yp == pos_label))
        fp = np.sum((yt != pos_label) & (yp == pos_label))
        return float(tp/(tp+fp)) if tp+fp > 0 else 0.0
    
    tp, fp, fn, labels_out, _ = _per_class_counts(yt, yp, labels)

    if average == "micro":
        global_tp = tp.sum()
        global_fp = fp.sum()
        return float(global_tp/(global_tp+global_fp)) if global_tp + global_fp > 0 else 0.0
    
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.where((tp + fp) > 0, tp / (tp + fp), 0.0)

    if average == "macro":
        return float(np.mean(per_class))
    if average is None:
        return per_class
    raise ValueError('average must be one of {"binary", "macro", "micro", None}.')


def recall_score(y_true: ArrayLike, y_pred: ArrayLike, *, average: Optional[str] = "binary", 
                 labels: Optional[Sequence] = None) -> Union[float, np.ndarray]:
    """
    Classification recall score, TP/(TP+FN).

    Parameters
    ----------
    y_true: array_like, shape (n_samples, )
        Array of true labels.
    y_pred: array_like, shape (n_samples, )
        Array of predicted labels.
    average: {"binary", "micro", "macro", None}, default = "binary"
        See 'precision_score' for details.
    labels: sequence, optional
        Class labels (inferred from data if unprovided).

    Returns
    -------
    float or ndarray
        recall scores of according to averaging method.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    
    if average == "binary":
        labels = np.unique(np.concatenate([yt, yp]))
        if labels.size != 2:
            raise ValueError("Binary average requires two distinct labels.")
        pos_label = np.max(labels)
        tp = np.sum((yt == pos_label) & (yp == pos_label))
        fn = np.sum((yt == pos_label) & (yp != pos_label))
        return float(tp/(tp+fn)) if tp+fn > 0 else 0.0
    
    tp, fp, fn, labels_out, _ = _per_class_counts(yt, yp, labels)

    if average == "micro":
        global_tp = tp.sum()
        global_fn = fn.sum()
        return float(global_tp/(global_tp+global_fn)) if global_tp + global_fn > 0 else 0.0
    
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)

    if average == "macro":
        return float(np.mean(per_class))
    if average is None:
        return per_class
    raise ValueError('average must be one of {"binary", "macro", "micro", None}.')


def f1_score(y_true: ArrayLike, y_pred: ArrayLike, *, average: Optional[str] = "binary", 
             labels: Optional[Sequence] = None) -> Union[float, np.ndarray]:
    """
    Harmonic mean of precision and recall scores, 2/(1/precision + 1/recall).

    Parameters
    ----------
    y_true: array_like, shape (n_samples, )
        Array of true labels.
    y_pred: array_like, shape (n_samples, )
        Array of predicted labels.
    average: {"binary", "micro", "macro", None}, default = "binary"
        See 'precision_score' for details.
    labels: sequence, optional
        Class labels (inferred from data if unprovided).

    Returns
    -------
    float or ndarray
        f1 scores of according to averaging method.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    
    if average == "binary":
        p = precision_score(yt, yp, average="binary", labels=labels)
        r = recall_score(yt, yp, average="binary", labels=labels)
        return float(2*p*r/(p+r)) if p+r>0 else 0.0

    if average == "micro":
        p = precision_score(yt, yp, average="micro", labels=labels)
        r = recall_score(yt, yp, average="micro", labels=labels)
        return float(2*p*r/(p+r)) if p+r>0 else 0.0
    
    tp, fp, fn, labels_out, _ = _per_class_counts(yt, yp, labels)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_scores = np.where(tp+fp>0, tp/(tp+fp), 0.0)
        r_scores = np.where((tp + fn) > 0, tp / (tp + fn), 0.0)
        f1_scores = np.where(r_scores+p_scores > 0, 2*r_scores*p_scores/(r_scores+p_scores), 0.0)
    if average == "macro":
        return float(np.mean(f1_scores))
    if average is None:
        return f1_scores
    raise ValueError('average must be one of {"binary", "macro", "micro", None}.')


def confusion_matrix(y_true: ArrayLike, y_pred: ArrayLike, *, labels: Optional[Sequence]) -> np.ndarray:
    """
    Confusion matrix of the true and predicted labels.

    Parameters
    ----------
    y_true: array_like, shape (n_samples, )
        Array of true labels.
    y_pred: array_like, shape (n_samples, )
        Array of predicted labels.
    labels: sequence, optional
        Class labels (inferred from data if unprovided).

    Returns
    -------
    ndarray, shape (n_labels, n_labels)
        Confusion matrix where rows = true labels, columns = predicted labels.
    """
    yt, yp = _validate_pair(y_true, y_pred)
    _, _, _, labels_out, conf_matrix = _per_class_counts(yt, yp, labels=labels)
    return conf_matrix


def roc_auc_score(y_true: ArrayLike, y_score: NumArrayLike) -> float:
    """
    ROC AUC metric for **binary** classification tasks.

    Parameters
    ----------
    y_true: array_like, shape (n_samples, )
        Array of true labels.
    y_score: num_array_like, shape (n_samples, )
        Array of predicted scores (higher score = more positive)
    
    Returns
    -------
    float
        Area under the ROC curve.
    """
    yt = _ensure_1d(y_true, "y_true")
    ys = _ensure_1d_numeric(y_score, "y_score")
    labels = np.unique(yt)
    if labels.size != 2:
        raise ValueError("y_true must contain exactly two classes of labels.")
    if np.all(yt==labels[0]) or np.all(yt==labels[1]):
        raise ValueError("y_true must contain at least one sample from each label class.")
    
    # Assign ascending rankings to scores. (e.g., ranks[i] = 3 --> ys[i] is the third smallest score)
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(ys)+1)

    # Calculate AUC from Mann-Whitney U.
    pos = yt == labels.max()
    n_pos = sum(pos)
    n_neg = len(yt) - n_pos
    sum_pos_ranks = np.sum(ranks[pos])
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def log_loss(y_true: ArrayLike, y_prob: ArrayLike, eps: float = 1e-15) -> float:
    """
    Logarithmic loss (cross-entropy) for binary and multi-class classification.

    Parameters
    ----------
    y_true: array_like, shape (n_samples, )
        Array of true labels.
    y_prob: array_like
        Array of predicted probabilities.
        - Binary: shape (n_samples, ) for P(class=1); shape (n_samples, 2) for [P0, P1].
        - Multiclass: shape (n_samples, K) for K classes.
    eps: float, default = 1e-15
        Small float value to avoid calculating log(0).
    
    Returns
    -------
    float
        Mean negative log-likelihood.
    """
    yt, probs, K = _validate_probs(y_true, y_prob)
    if (eps <= 0) or (not np.isfinite(eps)):
        raise ValueError(f"eps must be a positive and finite value; got {eps}.")
    
    labels = np.unique(yt)
    if K == 2 and labels.size == 2:
        label_to_col = {labels.min(): 0, labels.max(): 1}
    else:
        if labels.size != K:
            labels = np.arange(K)
        label_to_col = {lab : i for i, lab in enumerate(labels)}
    
    if probs.ndim == 2:
        probs_row_sums = probs.sum(axis=1)
        if not np.allclose(probs_row_sums, 1.0, atol=1e-6, rtol = 0.0):
            raise ValueError("All rows of y_prob must add up to 1.")
    
    p = np.clip(probs, eps, 1.0)
    cols = np.array([label_to_col.get(lab, None) for lab in yt])
    if np.any(cols == None):
        raise ValueError("Some labels in y_true cannot be mapped to a probability column.")
    log_likelihood = np.log(p[np.arange(K), cols.astype(int)])
    return -float(np.mean(log_likelihood))


# Regression metrics.

def mse(y_true: NumArrayLike, y_pred: NumArrayLike) -> float:
    """
    Mean Squared Error.
    """
    yt = _ensure_1d_numeric(y_true, "y_true")
    yp = _ensure_1d_numeric(y_pred, "y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"y_true and y_pred must have equal lengths; got {yt.shape[0]} and {yp.shape[0]}.")
    return float(np.mean((yt-yp)**2))


def rmse(y_true: NumArrayLike, y_pred: NumArrayLike) -> float:
    """
    Root Mean Squared Error
    """
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true: NumArrayLike, y_pred: NumArrayLike) -> float:
    """
    Mean Absolute Error.
    """
    yt = _ensure_1d_numeric(y_true, "y_true")
    yp = _ensure_1d_numeric(y_pred, "y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"y_true and y_pred must have equal lengths; got {yt.shape[0]} and {yp.shape[0]}.")
    return float(np.mean(np.abs(yt-yp)))


def r2_score(y_true: NumArrayLike, y_pred: NumArrayLike) -> float:
    """
    Coefficient of determination, R^2 = 1 - SS_res/SS_tot.
    """
    yt = _ensure_1d_numeric(y_true, "y_true")
    yp = _ensure_1d_numeric(y_pred, "y_pred")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"y_true and y_pred must have equal lengths; got {yt.shape[0]} and {yp.shape[0]}.")
    
    total_mean = np.mean(yt)
    ss_tot = np.sum((yt-total_mean)**2)
    ss_res = np.sum((yt-yp)**2)
    if ss_tot == 0.0:
        if ss_res == 0.0:
            return 1.0
        raise ValueError("R^2 is undefined when true values are constant and predictions are imperfect.")
    return float(1 - ss_res/ss_tot)
