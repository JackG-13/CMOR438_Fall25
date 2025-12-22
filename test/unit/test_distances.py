import pytest
import numpy as np
from ML_CMOR438.supervised_learning.distance_metrics import manhattan_distance, euclidean_distance, Lp_distance

def test_manhattan_distance_basic():
    assert manhattan_distance(np.array([1, 2, 3]), np.array([4, 0, 3])) == 5.0
    assert manhattan_distance([0, 0], [0, 0]) == 0.0

def test_euclidean_distance_basic():
    assert euclidean_distance(np.array([0, 0]), np.array([3, 4])) == 5.0
    assert euclidean_distance([1, 2, 3], [1, 2, 3]) == 0.0

def test_Lp_distance_basic():
    assert Lp_distance(np.array([1, 2]), np.array([4, 6]), 3) == 91**(1/3)
    assert Lp_distance(np.array([0, 0]), np.array([3, 4]), 2) == 5.0
    assert Lp_distance(np.array([1, 2, 1]), np.array([1, 1, 0]), 5) == 2**(1/5)

def test_invalid_shapes():
    with pytest.raises(ValueError):
        euclidean_distance(np.array([[1, 2], [3, 4]]), np.array([1, 2]))
    with pytest.raises(ValueError):
        manhattan_distance(np.array([1, 2, 3]), np.array([1, 2]))
    with pytest.raises(ValueError):
        Lp_distance(np.array([[1, 2], [3, 4]]), np.array([1, 2]), 5)

def test_invalid_types():
    with pytest.raises(TypeError):
        euclidean_distance(["a", "b"], [1, 2])
    with pytest.raises(TypeError):
        manhattan_distance([1, 2], [3, "y"])
    with pytest.raises(TypeError):
        Lp_distance([1, 2], [3, "y"], 4)

def test_symmetry_and_nonnegative():
    a, b = np.array([1, 2, 3]), np.array([4, 5, 6])
    assert euclidean_distance(a, b) == euclidean_distance(b, a)
    assert manhattan_distance(a, b) == manhattan_distance(b, a)
    assert Lp_distance(a, b, 3) == Lp_distance(b, a, 3)
    assert euclidean_distance(a, b) >= 0
    assert manhattan_distance(a, b) >= 0
    assert Lp_distance(a, b, 3) >= 0