import numpy as np
import pytest

from ML_CMOR438.supervised_learning.linear_regression import LinearRegression, RidgeRegression


def test_fit_predict_perfect_line_with_intercept():
    # y = 2 + 3x
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([2.0, 5.0, 8.0, 11.0])

    model = LinearRegression(fit_intercept=True, ridge=0.0)
    model.fit(X, y)

    preds = model.predict(X)
    assert np.allclose(preds, y, atol=1e-10)

    # coefficients_[0] is intercept, coefficients_[1] is slope
    assert np.allclose(model.coefficients_, np.array([2.0, 3.0]), atol=1e-10)


def test_fit_predict_no_intercept():
    # y = 3x (through origin)
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 3.0, 6.0, 9.0])

    model = LinearRegression(fit_intercept=False, ridge=0.0)
    model.fit(X, y)

    assert np.allclose(model.coefficients_, np.array([3.0]), atol=1e-10)
    assert np.allclose(model.predict(X), y, atol=1e-10)


def test_predict_before_fit_raises():
    model = LinearRegression()
    with pytest.raises(ValueError, match="has not been trained|not been trained yet"):
        model.predict(np.array([[1.0], [2.0]]))


def test_feature_mismatch_in_predict_raises():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 2.0])

    model = LinearRegression(fit_intercept=True)
    model.fit(X, y)

    # trained on 1 feature, query has 2 features
    with pytest.raises(ValueError, match="Number of features in X_query"):
        model.predict(np.array([[1.0, 2.0]]))


def test_singular_matrix_raises_without_ridge():
    # Perfect multicollinearity: x2 = 2*x1; with intercept => singular (X^T X not invertible)
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 6.0],
                  [4.0, 8.0]])
    y = np.array([1.0, 2.0, 3.0, 4.0])

    model = LinearRegression(fit_intercept=True, ridge=0.0)
    with pytest.raises(ValueError, match="singular"):
        model.fit(X, y)


def test_ridge_handles_collinearity_and_does_not_penalize_intercept():
    # Same collinear X; ridge should fit.
    X = np.array([[1.0, 2.0],
                  [2.0, 4.0],
                  [3.0, 6.0],
                  [4.0, 8.0]])
    y = np.array([10.0, 11.0, 12.0, 13.0])  # roughly intercept-driven linear trend

    model = RidgeRegression(fit_intercept=True, ridge=1.0)
    model.fit(X, y)

    # Sanity: produces finite coefficients and finite predictions
    assert np.all(np.isfinite(model.coefficients_))
    preds = model.predict(X)
    assert np.all(np.isfinite(preds))

    # Intercept not penalized: at least check it's not forced toward 0 in a trivial way
    # (Weak check: should be reasonably close to mean(y) when features are highly redundant.)
    assert abs(model.coefficients_[0] - np.mean(y)) < 5.0


def test_score_r2_is_one_on_perfect_fit():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([2.0, 5.0, 8.0, 11.0])

    model = LinearRegression(fit_intercept=True, ridge=0.0)
    model.fit(X, y)

    r2 = model.score(X, y)
    assert np.isclose(r2, 1.0, atol=1e-12)
