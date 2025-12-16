import numpy as np
import pytest

from ML_CMOR438.unsupervised_learning.pca import PCA


def test_transform_before_fit_raises():
    pca = PCA(n_components=1)
    with pytest.raises(ValueError, match="has not been fitted|fit before"):
        pca.transform(np.array([[1.0, 2.0]]))


def test_fit_rejects_n_components_gt_n_features():
    X = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
    pca = PCA(n_components=4)
    with pytest.raises(ValueError, match="cannot be greater than the number of features"):
        pca.fit(X)


def test_fit_sets_default_n_components_and_shapes():
    X = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    pca = PCA()  # n_components defaults to n_features after fit
    pca.fit(X)

    assert pca.n_components == 2
    assert pca._components is not None
    assert pca._components.shape == (2, 2)
    assert pca._explained_variance_ratio is not None
    assert pca._explained_variance_ratio.shape == (2,)
    assert pca._singular_values is not None
    assert pca._singular_values.shape == (2,)


def test_components_are_orthonormal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 5))

    pca = PCA(n_components=3).fit(X)
    C = pca._components
    assert C is not None

    # Orthonormal columns: C^T C ≈ I
    G = C.T @ C
    assert np.allclose(G, np.eye(3), atol=1e-8)


def test_explained_variance_ratio_sums_to_one_when_all_components():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 4))

    pca = PCA(n_components=4).fit(X)
    evr = pca._explained_variance_ratio
    assert evr is not None
    assert np.isclose(evr.sum(), 1.0, atol=1e-10)


def test_fit_transform_shapes_and_feature_mismatch_raises():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(10, 3))

    pca = PCA(n_components=2)
    Z = pca.fit_transform(X)
    assert Z.shape == (10, 2)

    with pytest.raises(ValueError, match="same number of features"):
        pca.transform(rng.normal(size=(5, 4)))


def test_transform_matches_manual_projection_on_components():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(20, 3))

    pca = PCA(n_components=2).fit(X)
    C = pca._components
    assert C is not None

    Z1 = pca.transform(X)
    Z2 = X @ C
    assert np.allclose(Z1, Z2, atol=1e-10)
