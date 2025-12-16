import numpy as np
import pytest

from ML_CMOR438.processing.preprocessing import (
    standardize,
    minmax_scale,
    maxabs_scale,
    l2_normalize_rows,
    train_test_split,
    train_val_test_split,
)

# Scaling and Normalization Methods

def test_standardize_basic_and_params():
    X = np.array([[1,2], [3,2], [5,2]])
    Z, params = standardize(X, return_params = True)
    assert Z.shape == X.shape
    assert np.allclose(Z[:, 1], 0.0)
    assert params["scale"][1] == 1.0 # zero variance scenario
    assert np.allclose(Z.mean(axis=0), 0.0)


def test_standardize_no_mean_or_std():
    X = np.array([[1,3], [2,4]])
    Z = standardize(X, with_mean=False, with_std=False, return_params=False)
    assert np.allclose(Z, X)
    Z = standardize(X, with_mean=True, with_std=False, return_params=False)
    assert not np.allclose(Z, X)
    assert np.allclose(Z.mean(axis=0), 0.0)


def test_minmax_scale_range_and_params():
    X = np.array([[0,10], [5,10], [10,10]])
    X_minmax, params = minmax_scale(X, return_params=True)
    assert X_minmax.shape == X.shape
    assert np.allclose(X_minmax[:, 0], [2.0, 2.5, 3.0])
    assert np.allclose(X_minmax[:, 1], 2.0)
    assert params["feature_range"] == (2.0, 3.0)
    assert params["scale"][1] == 1.0


def test_maxabs_scale_range_and_params():
    X = np.array([[-2,0], [1,0], [2,0]])
    X_maxabs, params = maxabs_scale(X, return_params=True)
    assert X_maxabs.shape == X.shape
    assert np.allclose(X_maxabs[:,0], [-1.0, 0.5, 1.0])
    assert np.allclose(X_maxabs[:,1], 0.0)
    assert params["scale"][1] == 1.0


def test_l2_scale_behavior():
    X = np.array([[3,4], [0,0]])
    X_l2 = l2_normalize_rows(X)
    assert np.isclose(np.linalg.norm(X_l2[0]), 1.0)
    assert np.allclose(X_l2[1], 0.0)
    with pytest.raises(ValueError):
        l2_normalize_rows(X, eps=0.0)


def test_scalers_input_validation():
    with pytest.raises(ValueError):
        standardize(np.array([1., 2., 3.]))
    with pytest.raises(TypeError):
        standardize([["a", "b"], ["c", "d"]])
    with pytest.raises(ValueError):
        minmax_scale(np.empty((0, 2)))
    with pytest.raises(ValueError):
        minmax_scale(np.ones((2, 2)), feature_range=(1, 1))
    with pytest.raises(ValueError):
        l2_normalize_rows(np.ones((2, 2)), eps=-1.0)

# Splitting Methods

def test_train_test_split_shape_and_determinism():
    X = np.arange(200).reshape(100,2)
    y = np.arange(100)
    X_tr1, X_te1, y_tr1, y_te1 = train_test_split(X, y, test_size = 0.3, random_state = 1)
    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, test_size = 0.3, random_state = 1)
    assert X_tr1.shape == (70, 2)
    assert X_te1.shape == (30, 2)
    assert np.array_equal(y_tr1, y_tr2)
    assert np.array_equal(X_te1, X_te2)
    # Test train_test_split without y.
    X_tr3, X_te3 = train_test_split(X, test_size=0.25, shuffle=False)
    assert X_tr3.shape == (75, 2)
    assert X_te3.shape == (25, 2)


def test_train_test_split_stratify():
    X = np.arange(150).reshape(75, 2)
    y = np.array([0,1,2] * 25)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size = 0.2, stratify=y, random_state=1)
    assert set(np.unique(y_tr)) == set(np.unique(y_te))
    assert X_tr.shape == (60, 2)
    assert X_te.shape == (15, 2)
    
    from collections import Counter
    labels_all = Counter(y)
    labels_te = Counter(y_te)
    for label in labels_all:
        expected_count = round(0.2*labels_all[label])
        assert abs(labels_te[label] - expected_count) <= 1


def test_train_val_test_split_shape_and_stratify():
    X = np.arange(200).reshape(100, 2)
    y = np.array([0,1,2,3]*25)
    X_tr, X_va, X_te, y_tr, y_va, y_te = train_val_test_split(X, y, test_size=0.2, val_size=0.2, stratify=y, random_state=1)
    assert X_tr.shape == (60, 2)
    assert X_va.shape == (20, 2)
    assert X_te.shape == (20, 2)
    assert set(np.unique(y_tr)) == set(np.unique(y_va)) == set(np.unique(y_te))


def test_split_input_validation():
    X = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    with pytest.raises(ValueError):
        train_test_split(np.arange(10), y)  # not 2D X
    with pytest.raises(ValueError):
        train_test_split(X, y[:-1])  # shape mismatch
    with pytest.raises(ValueError):
        train_test_split(X, y, test_size=1.5)
    with pytest.raises(TypeError):
        train_test_split(X, y, random_state="seed")
    with pytest.raises(ValueError):
        train_val_test_split(X, y, val_size=0.6, test_size=0.5)
    with pytest.raises(ValueError):
        train_val_test_split(X, y, val_size=-0.1, test_size=0.2)


def test_train_val_test_split_without_y():
    X = np.arange(100).reshape(50, 2)
    X_tr, X_va, X_te = train_val_test_split(X, test_size=0.3, val_size=0.1, random_state=1)
    assert X_tr.shape == (30, 2)
    assert X_va.shape == (5, 2)
    assert X_te.shape == (15, 2)
