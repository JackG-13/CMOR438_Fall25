"""
Implementation of the Perceptron algorithm for binary classification.
TODO: implement multi-class classification and regression.
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Optional, Sequence, Union, Callable

__all__ = ["Perceptron"]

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


def _ensure_1d_int(y: ArrayLike, name: str = "y") -> np.ndarray:
    """
    Ensure input is a 1-dimensional array of integers.
    """
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got {arr.ndim} dimensions.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.issubdtype(arr.dtype, np.integer):
        try:
            arr = arr.astype(int, copy=False)
        except (TypeError, ValueError) as e:
            raise TypeError(f"All elements of {name} must be integers.") from e
    else:
        arr = arr.astype(int, copy=False)
    return arr


## Activation functions

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Sigmoid activation function.
    """
    return 1 / (1 + np.exp(-z))

def _sign(z: np.ndarray) -> np.ndarray:
    """
    Sign activation function.
    """
    return np.where(z >= 0, 1, 0)

def _linear(z: np.ndarray) -> np.ndarray:
    """
    Linear activation function.
    """
    return z


## Cost functions

def _binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Binary cross-entropy loss function.
    """
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def _mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean squared error loss function.
    """
    return np.mean((y_true - y_pred) ** 2)

# Perceptron class

class Perceptron:
    """
    A class used to represent a single artificial neuron. 
    The single neuron is trained using stochastic gradient descent.

    Attributes
    ----------
    activation_function : function
        The activation function applied to the preactivation linear combination.
    
    cost_function : function
        The cost function used to measure model performance.

    random_state: int, optional
        Seed for random number generator for weight initialization. If None, no seed is set.

    w_ : numpy.ndarray
        The weights and bias of the single neuron. The last entry being the bias. 
        This attribute is created when the train method is called.

    errors_: list
        A list containing the average cost computed after each iteration of stochastic gradient descent per epoch. 
    """
    def __init__(self, activation_function: Callable = _sigmoid, cost_function: Callable = _binary_cross_entropy,
                 random_state: Optional[int] = None) -> None:
        self.activation_function = activation_function
        self.cost_function = cost_function
        self.random_state = random_state
        if self.random_state is not None:
            if (self.random_state < 0) or (not isinstance(self.random_state, int)):
                raise ValueError(f"random_state must be a non-negative integer or None; got {self.random_state}.")
        self.w_: Optional[np.ndarray] = None
        self.errors_: list[float] = []
    

    def _gradient(self, x_with_bias: np.ndarray, target: float) -> np.ndarray:
        """
        Compute gradient of the loss with respect to weights for a single sample.
        Assumes binary classification.
        """
        z = np.dot(self.w_, x_with_bias)
        a = self.activation_function(z)

        # Case 1: sigmoid + binary cross-entropy
        if self.activation_function is _sigmoid and self.cost_function is _binary_cross_entropy:
            return (a - target) * x_with_bias

        # Case 2: linear + MSE
        if self.activation_function is _linear and self.cost_function is _mse:
            return (a - target) * x_with_bias

        # Case 3: sigmoid + MSE
        if self.activation_function is _sigmoid and self.cost_function is _mse:
            return (a - target) * a * (1 - a) * x_with_bias

        # Fallback: not implemented combination
        raise NotImplementedError(
            "Gradient not implemented for this activation + cost combination. "
            "Use (sigmoid + BCE), (sigmoid + MSE), or (linear + MSE)."
        )


    def fit(self, X: ArrayLike, y: ArrayLike, learning_rate: float = 0.01, n_epochs: int = 100) -> "Perceptron":
        """
        Train the perceptron using stochastic gradient descent.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Training data.
        
        y : array_like, shape (n_samples,)
            Target values.
        
        learning_rate : float
            The learning rate for weight updates.
        
        n_epochs : int
            The number of epochs to train the model.

        Returns
        -------
        Perceptron
            The trained perceptron instance.
        """
        X_arr = _ensure_2d_float(X, name="X")
        y_arr = _ensure_1d_int(y, name="y")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Number of samples in X ({X_arr.shape[0]}) and y ({y_arr.shape[0]}) must be the same.")

        n_features = X_arr.shape[1]
        rng = np.random.default_rng(self.random_state)
        self.w_ = rng.random(n_features + 1)  # +1 for bias term

        for epoch in range(n_epochs):
            epoch_errors = []
            for xi, target in zip(X_arr, y_arr):
                x_with_bias = np.hstack([xi, 1])  # Add bias term
                gradient = self._gradient(x_with_bias, target)
                pred = self.activation_function(np.dot(self.w_, x_with_bias))
                self.w_ -= learning_rate * gradient
                epoch_errors.append(self.cost_function(np.array([target]), np.array([pred])))
            mean_epoch_error = np.mean(epoch_errors)
            self.errors_.append(mean_epoch_error)

        return self
    

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """
        Predict probability estimates for input samples.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Input data.

        Returns
        -------
        numpy.ndarray
            Probability estimates for each input sample.
        """
        if self.w_ is None:
            raise ValueError("The model has not been trained yet. Call 'fit' before 'predict_proba'.")

        X_arr = _ensure_2d_float(X, name="X")
        X_bias = np.hstack([X_arr, np.ones((X_arr.shape[0], 1))])
        linear_output = X_bias @ self.w_
        return self.activation_function(linear_output)


    def predict_class(self, X: ArrayLike, threshold: float = 0.5) -> np.ndarray:
        """
        Predict class labels for input samples.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Input data.
        
        threshold : float
            Threshold for converting probabilities to class labels.

        Returns
        -------
        numpy.ndarray
            Predicted class labels for each input sample.
        """
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

    
    def plot_costs(self) -> None:
        """
        Plot the error over epochs.
        """
        if not self.errors_:
            raise ValueError("No error data to plot. Train the model first.")

        import matplotlib.pyplot as plt

        plt.plot(range(1, len(self.errors_) + 1), self.errors_, marker='o')
        plt.xlabel('Epochs')
        plt.ylabel('Costs')
        plt.title('Perceptron Training Cost Over Epochs')
        plt.show()

    
    def score(self, X_query: ArrayLike, y_true: ArrayLike, threshold: float = 0.5) -> float:
        """
        Compute the accuracy of the perceptron on the given data.

        Parameters
        ----------
        X_query : array_like, shape (n_samples, n_features)
            Input data.
        
        y_true : array_like, shape (n_samples,)
            True class labels.
        
        threshold : float
            Threshold for converting probabilities to class labels.

        Returns
        -------
        float
            The accuracy of the perceptron on the given data.
        """
        from ..processing.postprocessing import accuracy_score
        y_true_arr = _ensure_1d_int(y_true, name="y_true")
        Xq = _ensure_2d_float(X_query, name="X_query")
        if Xq.shape[0] != y_true_arr.shape[0]:
            raise ValueError(f"Number of samples in X_query ({Xq.shape[0]}) and y_true ({y_true_arr.shape[0]}) must be the same.")
        y_pred = self.predict_class(Xq, threshold=threshold)
        return accuracy_score(y_true_arr, y_pred)