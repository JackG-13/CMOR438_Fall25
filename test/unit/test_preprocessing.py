# test/unit/test_preprocessing.py
import numpy as np
import pytest

from ML_CMOR438.processing.preprocessing import (
    _ensure_2d_numeric,
    _rng_from_seed,
    standardize,
    minmax_scale,
    maxabs_scale,
    train_test_split,
    train_val_test_split,
)


def test_ensure_2d_numeric_rejects_non_2d_and_empty():
    with pytest.raises(ValueError):
        _ensure_2d_numeric([1, 2, 3], "X")  # 1D
    with pytest.raises(ValueError):
        _ensure_2d_numeric(np.empty((0, 3)), "X")  # empty


def test_ensure_2d_numeric_converts_numeric_and_rejects_strings():
    X = [["1", "2"], ["3", "4"]]
    out = _ensure_2d_numeric(X, "X")
    assert out.dtype == float
    assert out.shape == (2, 2)

    with pytest.raises(TypeError):
        _ensure_2d_numeric([["a", "b"]], "X")


def test_rng_from_seed_reproducible_and_type_checked():
    r1 = _rng_from_seed(123).random(5)
    r2 = _rng_from_seed(123).random(5)
    assert np.allclose(r1, r2)

    with pytest.raises(TypeError):
        _rng_from_seed("123")


def test_standardize_mean_and_std_on_simple_data():
    X = np.array([[1.0, 10.0], [3.0, 14.0], [5.0, 18.0]])
    Xs, params = standardize(X, with_mean=True, with_std=True, return_params=True)

    # column means should be ~0
    assert np.allclose(Xs.mean(axis=0), 0.0, atol=1e-12)

    # column std should be ~1 when ddof=0
    assert np.allclose(Xs.std(axis=0, ddof=0), 1.0, atol=1e-12)

    assert set(params.keys()) == {"mean", "scale"}
    assert params["mean"].shape == (2,)
    assert params["scale"].shape == (2,)


def test_standardize_zero_variance_column_does_not_divide_by_zero():
    X = np.array([[2.0, 1.0], [2.0, 2.0], [2.0, 3.0]])  # col0 variance = 0
    Xs, params = standardize(X, with_mean=True, with_std=True, return_params=True)

    # constant column becomes all zeros after centering, should remain zeros after scaling
    assert np.allclose(Xs[:, 0], 0.0)
    # scale for constant column should be 1 (per implementation)
    assert params["scale"][0] == 1.0


def test_minmax_scale_basic_range_and_invalid_feature_range():
    X = np.array([[0.0, 10.0], [5.0, 20.0]])
    Xs, params = minmax_scale(X, feature_range=(-1.0, 1.0), return_params=True)

    assert np.allclose(Xs.min(axis=0), -1.0)
    assert np.allclose(Xs.max(axis=0), 1.0)
    assert params["feature_range"] == (-1.0, 1.0)

    with pytest.raises(ValueError):
        minmax_scale(X, feature_range=(1.0, 1.0))
    with pytest.raises(ValueError):
        minmax_scale(X, feature_range=("a", "b"))


def test_maxabs_scale_scales_by_max_abs_and_handles_zeros():
    X = np.array([[0.0, -2.0], [0.0, 4.0]])
    Xs, params = maxabs_scale(X, return_params=True)

    # col0 maxabs=0 => scale forced to 1, output remains 0
    assert np.allclose(Xs[:, 0], 0.0)
    assert params["scale"][0] == 1.0

    # col1 maxabs=4 => values divided by 4
    assert np.allclose(Xs[:, 1], np.array([-0.5, 1.0]))
    assert params["scale"][1] == 4.0


def test_train_test_split_sizes_and_reproducibility_with_seed():
    X = np.arange(50).reshape(25, 2).astype(float)
    y = np.arange(25)

    Xtr1, Xte1, ytr1, yte1 = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=7)
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=7)

    assert Xte1.shape[0] == 5
    assert Xtr1.shape[0] == 20
    assert yte1.shape[0] == 5
    assert ytr1.shape[0] == 20

    assert np.array_equal(Xtr1, Xtr2)
    assert np.array_equal(yte1, yte2)


def test_train_test_split_rejects_bad_test_size_and_shape_mismatch():
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.arange(9)  # mismatch

    with pytest.raises(ValueError):
        train_test_split(X, y)

    with pytest.raises(ValueError):
        train_test_split(X, np.arange(10), test_size=1.0)
    with pytest.raises(ValueError):
        train_test_split(X, np.arange(10), test_size=0.0)


def test_train_test_split_stratify_preserves_class_proportions_approximately():
    # 80 zeros, 20 ones
    X = np.zeros((100, 2), dtype=float)
    y = np.array([0] * 80 + [1] * 20)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)

    # Expect ~20% ones in both splits (allow small rounding)
    assert abs(yte.mean() - 0.20) <= 0.05
    assert abs(ytr.mean() - 0.20) <= 0.05


def test_train_val_test_split_sizes_sum_to_n():
    X = np.arange(120).reshape(60, 2).astype(float)
    y = np.arange(60)

    Xtr, Xva, Xte, ytr, yva, yte = train_val_test_split(
        X, y, test_size=0.2, val_size=0.1, shuffle=True, random_state=42
    )

    # sizes should sum to n
    assert Xtr.shape[0] + Xva.shape[0] + Xte.shape[0] == 60
    assert ytr.shape[0] + yva.shape[0] + yte.shape[0] == 60


def test_train_val_test_split_rejects_invalid_sizes():
    X = np.arange(20).reshape(10, 2).astype(float)
    y = np.arange(10)

    with pytest.raises(ValueError):
        train_val_test_split(X, y, test_size=0.9, val_size=0.2)  # sum >= 1
    with pytest.raises(ValueError):
        train_val_test_split(X, y, test_size=0.0, val_size=0.1)
    with pytest.raises(ValueError):
        train_val_test_split(X, y, test_size=0.2, val_size=0.0)
