import numpy as np
import pytest

from ML_CMOR438.supervised_learning.perceptron import Perceptron, _sigmoid, _linear, _mse, _binary_cross_entropy


def test_predict_proba_before_fit_raises():
    p = Perceptron()
    with pytest.raises(ValueError, match="not been trained|fit"):
        p.predict_proba(np.array([[0.0, 1.0]]))


def test_fit_shape_mismatch_raises():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1])  # wrong length
    p = Perceptron()
    with pytest.raises(ValueError, match="must be the same"):
        p.fit(X, y, n_epochs=1)


def test_fit_creates_weights_and_errors_length():
    X = np.array([[0.0, 0.0],
                  [1.0, 1.0]], dtype=float)
    y = np.array([0, 1], dtype=int)

    p = Perceptron(random_state=0)
    p.fit(X, y, learning_rate=0.1, n_epochs=5)

    assert p.w_ is not None
    assert p.w_.shape == (X.shape[1] + 1,)  # +1 bias
    assert len(p.errors_) == 5
    assert np.all(np.isfinite(p.errors_))


def test_predict_class_threshold_monotonicity():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 0, 1])

    p = Perceptron(random_state=0)
    p.fit(X, y, learning_rate=0.2, n_epochs=50)

    pred_lo = p.predict_class(X, threshold=0.1)
    pred_hi = p.predict_class(X, threshold=0.9)

    # Lower threshold => at least as many predicted 1s
    assert pred_lo.sum() >= pred_hi.sum()


def test_score_matches_manual_accuracy():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    p = Perceptron(random_state=1)
    p.fit(X, y, learning_rate=0.1, n_epochs=100)

    y_pred = p.predict_class(X, threshold=0.5)
    manual_acc = (y_pred == y).mean()

    assert np.isclose(p.score(X, y, threshold=0.5), manual_acc)


def test_linear_mse_combination_runs_and_outputs_finite_probs():
    # With linear activation, predict_proba returns linear outputs (not probabilities),
    # but should still be finite and shaped correctly.
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    p = Perceptron(activation_function=_linear, cost_function=_mse, random_state=0)
    p.fit(X, y, learning_rate=0.01, n_epochs=20)

    out = p.predict_proba(X)
    assert out.shape == (X.shape[0],)
    assert np.all(np.isfinite(out))


def test_unimplemented_activation_cost_combo_raises():
    # _sign + BCE is not implemented in _gradient -> should raise NotImplementedError during fit
    from ML_CMOR438.supervised_learning.perceptron import _sign  # import here so your_module is the single import you need to change

    X = np.array([[0.0], [1.0]])
    y = np.array([0, 1])

    p = Perceptron(activation_function=_sign, cost_function=_binary_cross_entropy, random_state=0)
    with pytest.raises(NotImplementedError, match="Gradient not implemented"):
        p.fit(X, y, n_epochs=1)
