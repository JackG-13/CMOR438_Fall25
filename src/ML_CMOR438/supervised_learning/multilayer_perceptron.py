"""
Implementation of the Perceptron algorithm for multi-class classification.
TODO: implement regression; include additional activation and cost functions.
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Optional, Sequence, Union, Callable, List

__all__ = ["MultiLayer_Perceptron"]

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


def _ensure_1d_int(y: ArrayLike, name = "y") -> np.ndarray:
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


def _ensure_layer_sizes(layer_sizes: List[int]) -> List[int]:
    """
    Ensure layer_sizes is a list of positive integers.
    """
    if not isinstance(layer_sizes, list):
        raise TypeError(f"layer_sizes must be a list of positive integers; got {type(layer_sizes)}.")
    if len(layer_sizes) < 2:
        raise ValueError("layer_sizes must contain at least two elements (input and output layers).")
    for i, size in enumerate(layer_sizes):
        if not isinstance(size, (int, np.integer)) or size <= 0:
            raise ValueError(f"Each element of layer_sizes must be a positive integer; got {size} at index {i}.")
    return [int(size) for size in layer_sizes]


## Activation functions

def _sigmoid(z):
    """
    Sigmoid activation function.
    """
    z = np.clip(z, -100, 100) # Prevent overflow
    return 1 / (1 + np.exp(-z))

def _d_sigmoid(z):
    """
    Derivative of the sigmoid function.
    """
    s = _sigmoid(z)
    return s * (1 - s)


## Cost functions

def _mse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Mean squared error loss function.
    """
    return 0.5 * np.sum((y_pred - y_true) ** 2, axis=1).mean()


# Multi-layer Perceptron class

class MultiLayer_Perceptron:
    """
    Multi-layer Perceptron (MLP) for supervised learning multi-class classification tasks.

    Parameters
    ----------
    layer_sizes : List[int]
        List specifying the number of neurons in each layer, including input and output layers.
    activation_function : Callable
        Activation function to use in the hidden layers.
    cost_function : Callable
        Cost function to use for training.
    random_state: Optional[int]
        Seed for random number generator for weight initialization. If None, no seed is set.
    
    Attributes
    ----------
    weights_ : List[np.ndarray]
        List of weight matrices for each layer.
    errors_ : List[float]
        List containing the average cost computed after each epoch.
    """ 
    def __init__(self, layer_sizes: List[int], activation_function: Callable = _sigmoid, 
                 cost_function: Callable = _mse, random_state: Optional[int] = None) -> None:
        self.layer_sizes = _ensure_layer_sizes(layer_sizes)
        self.activation_function = activation_function
        self.cost_function = cost_function
        self.random_state = random_state
        if self.random_state is not None:
            if (self.random_state < 0) or (not isinstance(self.random_state, (int, np.integer))):
                raise ValueError(f"random_state must be a non-negative integer or None; got {self.random_state}.")
        
        self.weights_: Optional[List[np.ndarray]] = None
        self.errors_: List[float] = []
    

    def _one_hot_encode(self, y: np.ndarray, n_classes: int) -> np.ndarray:
        """
        Implement one-hot encoding for class labels.

        Parameters
        ----------
        y : np.ndarray, shape (n_samples, )
            Class labels.
        n_classes : int
            Number of unique classes.
        
        Returns
        -------
        np.ndarray, shape (n_samples, n_classes)
            One-hot encoded representation of class labels.
        """
        y_arr = _ensure_1d_int(y, "y")
        if (not isinstance(n_classes, (int, np.integer))) or (n_classes < 0): 
            raise ValueError(f"n_classes must be a positive integer; got {n_classes}.")
        if n_classes < np.unique(y_arr).size:
            raise ValueError(f"n_classes {n_classes} is less than number of unique classes {np.unique(y_arr).size} in y.")
        n_samples = y_arr.shape[0]
        one_hot = np.zeros((n_samples, n_classes), dtype=int)
        one_hot[np.arange(n_samples), y_arr] = 1
        return one_hot



    def fit(self, X: ArrayLike, y: ArrayLike, n_epochs: int = 100, learning_rate: float = 0.01) -> MultiLayer_Perceptron:
        """
        Train the MLP using stochastic gradient descent.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            Training data.
        y : array_like, shape (n_samples, )
            Target labels.
        n_epochs : int, default = 100
            Number of epochs for training.
        learning_rate : float, default = 0.01
            Learning rate for weight updates.
        
        Returns
        -------
        self : MultiLayer_Perceptron
            Fitted MLP instance.
        """
        X_arr = _ensure_2d_float(X, "X")
        X_arr = X_arr.astype(np.float32, copy=False)
        y_arr = _ensure_1d_int(y, "y")
        if self.layer_sizes[0] != X_arr.shape[1]:
            raise ValueError(f"Input layer size {self.layer_sizes[0]} does not match number of features {X_arr.shape[1]}.")
        if self.layer_sizes[-1] < np.unique(y_arr).size:
            raise ValueError(f"Output layer size {self.layer_sizes[-1]} is less than number of classes {np.unique(y_arr).size}.")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Number of samples in X ({X_arr.shape[0]}) does not match number of labels in y ({y_arr.shape[0]}).")
        
        # Weight initialization
        self.weights_ = []
        rng = np.random.default_rng(self.random_state)
        for i in range(len(self.layer_sizes) - 1):
            weight_matrix = rng.normal(
                loc=0.0, scale=np.sqrt(1 / (self.layer_sizes[i] + 1)), 
                size=(self.layer_sizes[i + 1], self.layer_sizes[i] + 1)  # +1 for bias term
            ) # Use small normal random variables for weight initialization
            self.weights_.append(weight_matrix)
        
        # Parameter initialization
        y_arr = self._one_hot_encode(y_arr, self.layer_sizes[-1])
        predict = self.predict_proba(X_arr, back_propagation=False)
        self.errors_ = [self.cost_function(predict, y_arr)]
        L = len(self.weights_)

        # Fit model
        for _ in range (n_epochs):
            epoch_errors = []
            idx = rng.permutation(X_arr.shape[0]) # Shuffle indices in each epoch to enhance SGD performance.
            for i in idx: # SGD: Iterate through sample points.
                xi = X_arr[i].reshape(1, -1)
                target = y_arr[i].reshape(1, -1)
                Z, A = self.predict_proba(xi, back_propagation=True) # Forward pass
                deltas = [None] * L # Gradients
                deltas[L-1] = (A[-1] - target) * A[-1] * (1 - A[-1])
                # Back-propagation
                for l in range (L-2, -1, -1):
                    deltas[l] = (deltas[l+1] @ self.weights_[l+1][:, :-1]) * A[l+1] * (1 - A[l+1])
                for l in range (L):
                    self.weights_[l] -= learning_rate * (deltas[l].T @ np.hstack([A[l], np.ones((1, 1))])) # Update weights
                pred = A[-1]
                epoch_errors.append(self.cost_function(pred, target))
            self.errors_.append(np.mean(epoch_errors))
        
        return self


    def predict_proba(self, X_query: ArrayLike, back_propagation: bool = False) -> Union[np.ndarray, Tuple[List[np.ndarray], List[np.ndarray]]]:
            """
            Predict sigmoid scores for input samples.

            Parameters
            ----------
            X_query : array_like, shape (n_samples, n_features)
                Query data.
            back_propagation : bool, default = False
                If True, return the pre- and post-activation values for each layer for backpropagation.

            Returns
            -------
            - np.ndarray, shape (n_samples, n_classes)
                If back_propagation is False, predicted sigmoid scores for each class.
            - Tuple[List[np.ndarray], List[np.ndarray]]
                If back_propagation is True, a tuple containing lists of pre-activation (z) and post-activation (a) values for each layer.
            """
            if self.weights_ is None:
                raise ValueError("The model has not been trained yet. Please call 'fit' before prediction.")
            
            X_arr = _ensure_2d_float(X_query, "X_query")
            if self.layer_sizes[0] != X_arr.shape[1]:
                raise ValueError(f"Input layer size {self.layer_sizes[0]} does not match number of features {X_arr.shape[1]}.")

            n_samples = X_arr.shape[0]
            a = X_arr
            Z = []
            A = [X_arr]
            for weight_matrix in self.weights_:
                a = np.hstack([a, np.ones((n_samples, 1))])  # Add bias term
                z = np.dot(a, weight_matrix.T)
                a = self.activation_function(z)
                Z.append(z)
                A.append(a)
            
            if back_propagation:
                return Z, A
            return A[-1]


    def predict(self, X_query: ArrayLike) -> np.ndarray:
            """
            Predict class labels for input samples.

            Parameters
            ----------
            X_query : array_like, shape (n_samples, n_features)
                Query data.

            Returns
            -------
            np.ndarray, shape (n_samples, )
                Predicted class labels.
            """
            proba = self.predict_proba(X_query)
            return np.argmax(proba, axis=1)


    def score(self, X_query: ArrayLike, y_true: ArrayLike) -> float:
            """
            Compute the accuracy of the model on the given data.

            Parameters
            ----------
            X_query : array_like, shape (n_samples, n_features)
                Query data.
            y_true : array_like, shape (n_samples, )
                True class labels.

            Returns
            -------
            float
                Accuracy of the model on the given data.
            """
            from ML_CMOR438.processing.postprocessing import accuracy_score
            X_arr = _ensure_2d_float(X_query, "X_query")
            y_arr = _ensure_1d_int(y_true, "y_true")
            if X_arr.shape[0] != y_arr.shape[0]:
                raise ValueError(f"Number of samples in X_query ({X_arr.shape[0]}) does not match number of labels in y_true ({y_arr.shape[0]}).")
            
            y_pred = self.predict(X_arr)
            return accuracy_score(y_arr, y_pred)