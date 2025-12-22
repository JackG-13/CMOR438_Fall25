import numpy as np
import pytest

from ML_CMOR438.supervised_learning.multilayer_perceptron import MultiLayer_Perceptron


def test_predict_before_fit_raises():
    mlp = MultiLayer_Perceptron(layer_sizes=[2, 3, 2], random_state=0)
    with pytest.raises(ValueError, match="has not been trained|call 'fit'"):
        mlp.predict_proba(np.array([[0.0, 1.0]]))


def test_fit_input_layer_mismatch_raises():
    X = np.array([[0.0, 1.0, 2.0]])  # 3 features
    y = np.array([0])
    mlp = MultiLayer_Perceptron(layer_sizes=[2, 3, 2], random_state=0)  # expects 2 features
    with pytest.raises(ValueError, match="Input layer size"):
        mlp.fit(X, y, n_epochs=1)


def test_fit_output_layer_too_small_raises():
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 1])
    mlp = MultiLayer_Perceptron(layer_sizes=[2, 3, 1], random_state=0)  # needs >= 2 classes
    with pytest.raises(ValueError, match="Output layer size"):
        mlp.fit(X, y, n_epochs=1)


def test_predict_shapes_and_types_after_fit():
    # tiny 3-class toy set
    X = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ])
    y = np.array([0, 1, 2, 2])

    mlp = MultiLayer_Perceptron(layer_sizes=[2, 4, 3], random_state=0)
    mlp.fit(X, y, n_epochs=2, learning_rate=0.1)

    proba = mlp.predict_proba(X)
    assert proba.shape == (X.shape[0], 3)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    pred = mlp.predict(X)
    assert pred.shape == (X.shape[0],)
    assert pred.dtype.kind in {"i", "u"}  # integer labels
    assert set(pred.tolist()).issubset({0, 1, 2})


def test_predict_proba_backprop_returns_lists_with_expected_lengths():
    X = np.array([[0.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1])

    mlp = MultiLayer_Perceptron(layer_sizes=[2, 3, 2], random_state=1)
    mlp.fit(X, y, n_epochs=1, learning_rate=0.1)

    Z, A = mlp.predict_proba(X, back_propagation=True)
    # L = number of weight matrices = layers-1
    assert isinstance(Z, list) and isinstance(A, list)
    assert len(Z) == len(mlp.weights_)
    assert len(A) == len(mlp.weights_) + 1  # includes input activations
    assert A[0].shape == X.shape
    assert A[-1].shape == (X.shape[0], 2)


def test_errors_history_is_recorded_and_nonincreasing_trend_on_easy_problem():
    # Easy: class is determined by x0 > 0.5 (3-class output still allowed; we use 2 classes)
    X = np.array([[0.0], [0.1], [0.9], [1.0]], dtype=float)
    y = np.array([0, 0, 1, 1])

    mlp = MultiLayer_Perceptron(layer_sizes=[1, 3, 2], random_state=0)
    mlp.fit(X, y, n_epochs=10, learning_rate=0.5)

    # errors_ includes initial loss + per-epoch averages
    assert len(mlp.errors_) == 1 + 10
    assert np.all(np.isfinite(mlp.errors_))
    # Not guaranteed strictly decreasing, but last should usually be <= first on this easy setup
    assert mlp.errors_[-1] <= mlp.errors_[0] + 1e-8
