"""
Implement the Decision Tree algorithm for classification (binary) and regression tasks.
The regression tree algorithm is subsumed as the "DecisionTreeRegressor" class.
"""

from __future__ import annotations
from typing import Union, Optional, Callable, Tuple, List, Sequence
import numpy as np

from ML_CMOR438.processing.postprocessing import accuracy_score

__all__ = ["DecisionTreeClassifier", "DecisionTreeRegressor"]

ArrayLike = Union[np.ndarray, Sequence[float], Sequence[Sequence[float]]]

# Helper functions

def _ensure_2d_numeric(X: ArrayLike, name: str = "X") -> np.ndarray:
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


def _ensure_1d(y: ArrayLike, name: str = "y") -> np.ndarray:
    """
    Ensure input is a 1-dimensional array. Does not specify type for classification tasks.
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got {y_arr.ndim} dimensions.")
    if y_arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return y_arr


# Impurity measures

def _entropy_impurity(y: np.ndarray, eps: float = 1e-12, return_pred: bool = False) -> Union[float, Tuple[float, int]]:
    """
    Calculate the entropy impurity of a set of labels for classification.
    
    Parameters
    ----------
    y: np.ndarray
        1D array of class labels.
    eps: float, default = 1e-12
        Small value to avoid log(0).
    return_pred: bool, default = False
        If True, also return the predicted class (most frequent class).
    
    Returns
    -------
    float
        Entropy impurity value.
    int, optional
        Predicted class (most frequent class) if return_pred is True.
    """
    y_arr = _ensure_1d(y, name="y")
    if (eps <= 0) or (not isinstance(eps, (float, int))):
        raise ValueError(f"eps must be a positive float; got {eps}.")
    classes, counts = np.unique(y_arr, return_counts=True)
    probabilities = counts / counts.sum()
    probabilities = np.clip(probabilities, eps, 1.0)
    entropy = -np.sum(probabilities * np.log2(probabilities))
    if return_pred:
        return entropy, classes[np.argmax(counts)]
    return entropy

def _gini_impurity(y: np.ndarray, eps: Optional[float] = None, return_pred: bool = False) -> Union[float, Tuple[float, int]]: # eps as placeholder
    """
    Calculate the Gini impurity of a set of labels for classification.
    
    Parameters
    ----------
    y: np.ndarray
        1D array of class labels.
    return_pred: bool, default = False
        If True, also return the predicted class (most frequent class).
    
    Returns
    -------
    float
        Gini impurity value.
    int, optional
        Predicted class (most frequent class) if return_pred is True.
    """
    y_arr = _ensure_1d(y, name="y")
    classes, counts = np.unique(y_arr, return_counts = True)
    probabilities = counts / counts.sum()
    gini = 1.0 - np.sum(probabilities ** 2)
    if return_pred:
        return gini, classes[np.argmax(counts)]
    return gini

def _variance_impurity(y: np.ndarray, eps: float = 1e-12) -> float: # eps as placeholder
    """
    Calculate the variance impurity of a set of target values for regression.
    
    Parameters
    ----------
    y: np.ndarray
        1D array of target values.

    Returns
    -------
    float
        Variance impurity value.
    """
    y_arr = _ensure_1d(y, name="y")
    return np.var(y_arr)

def _information_gain(y_left: np.ndarray, y_right: np.ndarray, parent_impurity: float, impurity_measure: Callable = _entropy_impurity, eps: float = 1e-12) -> float:
    """
    Calculate the information gain of a given split of labels.
    
    Parameters
    ----------
    y_left: np.ndarray
        1D array of class labels on the left child.
    y_right: np.ndarray
        1D array of class labels on the right child.
    impurity_measure: Callable, default = _entropy_impurity
        Function to calculate impurity (entropy or Gini).
    eps: float, default = 1e-12
        Small value to avoid log(0) if needed by the impurity measure.

    Returns
    -------
    float
        Information gain from the split.
    """
    y_left = _ensure_1d(y_left, name="y_left")
    y_right = _ensure_1d(y_right, name="y_right")
    if (eps <= 0) or (not isinstance(eps, (float, int))):
        raise ValueError(f"eps must be a positive float; got {eps}.")
    if impurity_measure not in {_entropy_impurity, _gini_impurity, _variance_impurity}:
        raise ValueError(f"impurity_measure must be either _entropy_impurity, _gini_impurity, or _variance_impurity; got {impurity_measure}.")
    
    n_left = y_left.shape[0]
    n_right = y_right.shape[0]
    n_total = n_left + n_right
    if n_total == 0:
        return 0.0

    left_impurity = impurity_measure(y_left, eps=eps)
    right_impurity = impurity_measure(y_right, eps=eps)
    weighted_impurity = (n_left / n_total) * left_impurity + (n_right / n_total) * right_impurity
    return parent_impurity - weighted_impurity


# Optimal split function

def _optimal_split(X: np.ndarray, y: np.ndarray, impurity_measure: Callable, tree_type: str) -> Tuple[Optional[int], Optional[float], float, float]:
    """
    Find the optimal feature index and threshold to split the data for maximum information gain.
    
    Parameters
    ----------
    X : np.ndarray
        2D array of features.
    y : np.ndarray
        1D array of labels or target values.
    impurity_measure : Callable
        Function to calculate impurity.
    tree_type : str
        Type of decision tree: "Classifier" or "Regressor".
    
    Returns
    -------
    Tuple[Optional[int], Optional[float], float, float]
        feature_idx: Index of the feature to split on. None if no valid split found.
        threshold: Threshold value to split on. None if no valid split found.
        parent_impurity: Impurity measure of the parent node.
        information_gain: Information gain achieved by this split.
    """
    X_arr = _ensure_2d_numeric(X, name="X")
    y_arr = _ensure_1d(y, name="y")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"Number of samples in X and y must be equal; got {X_arr.shape[0]} and {y_arr.shape[0]}.")
    if tree_type not in {"Classifier", "Regressor"}:
        raise ValueError(f"tree_type must be either 'Classifier' or 'Regressor'; got {tree_type}.")
    
    n_samples, n_features = X_arr.shape
    best_gain = 0.0
    best_feature_idx = None
    best_threshold = None

    if tree_type == "Classifier":
        if impurity_measure not in {_entropy_impurity, _gini_impurity}:
            raise ValueError(f"impurity_measure must be either _entropy_impurity or _gini_impurity for classification; got {impurity_measure}.")
    else:
        if impurity_measure != _variance_impurity:
            raise ValueError(f"impurity_measure must be _variance_impurity for regression; got {impurity_measure}.")
    parent_impurity = impurity_measure(y_arr)

    for feature_idx in range (n_features):
        feature_order = np.argsort(X_arr[:, feature_idx])
        feature_vals = X_arr[feature_order, feature_idx]
        y_ordered = y_arr[feature_order]
        if feature_vals.size <= 1:
            continue # No valid split possible.
        y_left = []
        y_right = y_ordered.copy()
        for i in range (len(y_ordered)-1):
            if feature_vals[i] == feature_vals[i + 1]:
                # Skip identical feature values to avoid redundant splits.
                continue
            threshold = (feature_vals[i] + feature_vals[i + 1]) / 2.0
            y_left = y_ordered[:i+1]
            y_right = y_ordered[i+1:]
            ig = _information_gain(y_left, y_right, parent_impurity, impurity_measure=impurity_measure)
            if ig > best_gain:
                best_gain = ig
                best_feature_idx = feature_idx
                best_threshold = threshold
    
    return best_feature_idx, best_threshold, parent_impurity, best_gain



# Base Classes

class Node:
    """
    A node in the decision tree.
    
    Attributes
    ----------
    feature_idx: int, optional.
        Index of the feature to split on at this node. If None, this is a leaf node.
    threshold: float, optional.
        Threshold value for the feature to split on at this node. If None, this is a leaf node.
    left: Node, optional.
        Left child node. If None, this is a leaf node.
    right: Node, optional.
        Right child node. If None, this is a leaf node.
    value: float or int, optional.
        Predicted value (for regression) or class label (for classification) if leaf node.
    impurity: float
        Impurity measure at this node.
    """
    def __init__(self):
        self.feature: Optional[int] = None
        self.threshold: Optional[float] = None
        self.left: Optional[Node] = None
        self.right: Optional[Node] = None
        
        self.value: Optional[Union[float, int]] = None
        self.impurity: Optional[float] = None


class DecisionTreeBase:
    """
    Base class for Decision Tree algorithms.
    Included methods and attributes shared by both classifier and regressor.

    Attributes
    ----------
    tree_type: str = {"Classifier", "Regressor"}
        Type of decision tree: "Classifier" for classification tasks, "Regressor" for regression tasks.
    impurity_measure: Callable
        Function to calculate impurity (entropy or Gini) for classification tasks.
    max_depth: int, optional
        Maximum depth of the tree. If None, nodes are expanded until all leaves are pure.
    min_samples_split: int, default = 2
        Minimum number of samples required to split an internal node.
    min_gain: float, default = 1e-7
        Minimum information gain required to split a node.
    root: Node
        Root node of the decision tree.
    n_features_: int
        Number of features in the training data.
    classes_: ndarray
        Different classes in the training data.
    """
    def __init__(self, tree_type: str, impurity_measure: Callable, max_depth: Optional[int] = None, 
                 min_samples_split: int = 2, min_gain: float = 1e-7):
        if tree_type not in {"Classifier", "Regressor"}:
            raise ValueError(f"type must be either 'Classifier' or 'Regressor'; got {tree_type}.")
        if max_depth is not None:
            if (not (isinstance(max_depth, (int, np.integer)))) or (max_depth <= 0):
                raise ValueError(f"max_depth must be a positive integer or None; got {max_depth}.")
        if (not (isinstance(min_samples_split, (int, np.integer)))) or (min_samples_split < 2):
            raise ValueError(f"min_samples_split must be an integer >= 2; got {min_samples_split}.")
        if (not isinstance(min_gain, (float, int))) or (min_gain < 0):
            raise ValueError(f"min_gain must be a non-negative float; got {min_gain}.")
        
        self.tree_type = tree_type
        self.impurity_measure = impurity_measure
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = float(min_gain)

        self.root: Optional[Node] = None
        self.n_features_: Optional[int] = None
        self.classes_: Optional[np.ndarray] = None


    def _make_leaf(self, y: np.ndarray) -> Node:
        """
        Create a leaf node when termination requirements are met.
        
        Parameters
        ----------
        y : np.ndarray
            1D array of labels or target values for samples at this node.

        Returns
        -------
        Node
            The created leaf node.
        """
        y_arr = _ensure_1d(y, name="y")
        leaf_node = Node()
        if self.tree_type == "Classifier":
            leaf_node.impurity, leaf_node.value = self.impurity_measure(y_arr, return_pred=True)
        else:
            leaf_node.value = np.mean(y_arr)
            leaf_node.impurity = np.var(y_arr)
        return leaf_node

    
    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        """
        Recursively grow the decision tree.
        
        Parameters
        ----------
        X : np.ndarray
            2D array of features.
        y : np.ndarray
            1D array of labels or target values.
        depth : int
            Current depth of the tree.
        
        Returns
        -------
        Node
            The root node of the grown subtree.
        """
        X_arr = _ensure_2d_numeric(X, name="X")
        y_arr = _ensure_1d(y, name="y")

        # Check termination conditions.
        if (self.max_depth is not None) and (depth >= self.max_depth): # Max depth achieved.
            return self._make_leaf(y_arr)
        if y_arr.size < self.min_samples_split: # Node too small to keep splitting.
            return self._make_leaf(y_arr)
        if np.unique(y_arr).size == 1: # Pure node achieved.
            return self._make_leaf(y_arr)
        
        feature, threshold, impurity, ig = _optimal_split(X_arr, y_arr, self.impurity_measure, tree_type=self.tree_type)
        if (feature is None) or (ig < self.min_gain): # No valid split found or insufficient gain.
            return self._make_leaf(y_arr)
        
        # Create leaf nodes
        left_mask = X_arr[:, feature] <= threshold
        right_mask = X_arr[:, feature] > threshold
        left_node = self._grow(X_arr[left_mask], y_arr[left_mask], depth + 1)
        right_node = self._grow(X_arr[right_mask], y_arr[right_mask], depth + 1)

        # Create internal node
        internal_node = Node()
        internal_node.feature = feature
        internal_node.threshold = threshold
        internal_node.left = left_node
        internal_node.right = right_node
        if self.tree_type == "Classifier":
            internal_node.impurity, internal_node.value = self.impurity_measure(y_arr, return_pred=True)
        else:
            internal_node.impurity = np.var(y_arr)
            internal_node.value = np.mean(y_arr)
        
        return internal_node


    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeBase:
        """
        Fit the decision tree to the training data.

        Parameters
        ----------
        X : array_like, shape (n_samples, n_features)
            2D array-like of features.
        y : array_like, shape (n_samples,)
            1D array-like of labels or target values.
        
        Returns
        -------
        DecisionTreeBase
            The fitted decision tree instance.
        """
        X_arr = _ensure_2d_numeric(X, name="X")
        y_arr = _ensure_1d(y, name="y")
        self.n_features_ = X_arr.shape[1]
        if self.tree_type == "Classifier":
            self.classes_ = np.unique(y_arr)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Number of samples in X and y must be equal; got {X_arr.shape[0]} and {y_arr.shape[0]}.")
        
        self.root = self._grow(X_arr, y_arr, depth=0)
        return self

    
    def predict(self, X_query: ArrayLike) -> np.ndarray:
        """
        Generated predicted values or labels for given queries.

        Parameters
        ----------
        X_query: array_like, shape (n_query, n_features)
            2D matrix of queries.
        
        Return
        ------
        ndarray
            Predicted values or labels of the given queries.
        """
        Xq = _ensure_2d_numeric(X_query, "X_query")
        if self.root is None:
            raise ValueError('''Model has not been fit. Run 'fit' before calling predict.''')
        if Xq.shape[1] < self.n_features_:
            raise ValueError(f"Not all features in the fitted data are in the query.")
        
        cur_node = self.root
        n_queries = Xq.shape[0]
        predictions = np.zeros(n_queries, dtype=float if self.tree_type == "Regressor" else int)

        for i in range (n_queries):
            cur_node = self.root
            while (cur_node.left is not None) and (cur_node.right is not None):
                feature_idx = cur_node.feature
                threshold = cur_node.threshold
                if Xq[i, feature_idx] <= threshold:
                    cur_node = cur_node.left
                else:
                    cur_node = cur_node.right
            predictions[i] = cur_node.value
        
        return predictions


    def print(self, feature_names: Optional[List[str]] = None) -> None:
        """
        Print the structure of the decision tree.
        """
        if feature_names is None:
            feature_names = [f"Feature {i}" for i in range(1, self.n_features_ + 1)]
        else:
            if len(feature_names) != self.n_features_:
                raise ValueError(f"Length of feature_names must match number of features; got {len(feature_names)} and {self.n_features_}.")
    
        def _print_node(node: Node, depth: int) -> None:
            indent = "|" + "   |" * depth + "---"
            if node.left is None and node.right is None:
                print(f"{indent}Leaf: Predict = {node.value:.3f}, Impurity = {node.impurity:.3f}")
            else:
                print(f"{indent}{feature_names[node.feature]} <= {node.threshold:.3f}, Impurity = {node.impurity:.3f}")
                if node.left is not None:
                    _print_node(node.left, depth + 1)
                if node.right is not None:
                    _print_node(node.right, depth + 1)
        
        if self.root is None:
            print("The decision tree is empty. Fit the model before printing.")
        else:
            _print_node(self.root, depth=0)

# Decision Tree Classifier Sub-class

class DecisionTreeClassifier(DecisionTreeBase):
    """
    Decision Tree Classifier using either Entropy or Gini impurity measures.

    Parameters
    ----------
    impurity_measure: Callable, default = _entropy_impurity
        Function to calculate impurity (either _entropy_impurity or _gini_impurity).
    max_depth: int, optional
        Maximum depth of the tree. If None, nodes are expanded until all leaves are pure.
    min_samples_split: int, default = 2
        Minimum number of samples required to split an internal node.
    min_gain: float, default = 1e-7
        Minimum information gain required to split a node.
    """
    def __init__(self, impurity_measure: Callable = _entropy_impurity, max_depth: Optional[int] = None, 
                 min_samples_split: int = 2, min_gain: float = 1e-7):
        super().__init__(tree_type="Classifier", impurity_measure=impurity_measure, 
                         max_depth=max_depth, min_samples_split=min_samples_split, min_gain=min_gain)

    def score(self, X_query: ArrayLike, y_true: ArrayLike) -> float:
        """
        Prediction accuracy score of the decision tree classifier.

        Parameters
        ----------
        X_query: ndarray, shape (n_query, n_features)
            2D input of queries.
        y_true: ndarray, shape (n_query, )
            1D inut of true labels.
        
        Returns
        -------
        float
            Accuracy score of the predictions.
        """
        from ML_CMOR438.processing.postprocessing import accuracy_score
        Xq = _ensure_2d_numeric(X_query, "X_query")
        y_true = _ensure_1d(y_true)
        if Xq.shape[0] != y_true.shape[0]:
            raise ValueError(f"Number of samples in X_query and y_true must be equal; got {Xq.shape[0]} and {y_true.shape[0]}.")
        if not np.isin(np.unique(y_true), self.classes_).all():
            raise ValueError("y_true contains classes not seen in training data.")
        y_pred = self.predict(Xq)
        return accuracy_score(y_true, y_pred)


# Decision Tree Regressor Sub-class

class DecisionTreeRegressor(DecisionTreeBase):
    """
    Decision Tree Regressor using either variance as the impurity measure.

    Parameters
    ----------
    impurity_measure: Callable, default = _entropy_impurity
        Function to calculate impurity (either _entropy_impurity or _gini_impurity).
    max_depth: int, optional
        Maximum depth of the tree. If None, nodes are expanded until all leaves are pure.
    min_samples_split: int, default = 2
        Minimum number of samples required to split an internal node.
    min_gain: float, default = 1e-7
        Minimum information gain required to split a node.
    """
    def __init__(self, max_depth: Optional[int] = None, min_samples_split: int = 2, min_gain: float = 1e-7):
        super().__init__(tree_type="Regressor", impurity_measure=_variance_impurity, 
                         max_depth=max_depth, min_samples_split=min_samples_split, min_gain=min_gain)

    def score(self, X_query: ArrayLike, y_true: ArrayLike) -> float:
        """
        Prediction R^2 score of the decision tree regressor.

        Parameters
        ----------
        X_query: ndarray, shape (n_query, n_features)
            2D input of queries.
        y_true: ndarray, shape (n_query, )
            1D inut of true labels.
        
        Returns
        -------
        float
            R^2 score of the predictions.
        """
        from ML_CMOR438.processing.postprocessing import r2_score
        Xq = _ensure_2d_numeric(X_query, "X_query")
        y_true = _ensure_1d(y_true)
        if Xq.shape[0] != y_true.shape[0]:
            raise ValueError(f"Number of samples in X_query and y_true must be equal; got {Xq.shape[0]} and {y_true.shape[0]}.")
        y_pred = self.predict(Xq)
        return r2_score(y_true, y_pred)

