import numpy as np
import pytest

from ML_CMOR438.supervised_learning.logistic_regression import LogisticRegression, _sigmoid


def test_sigmoid_outputs_in_0_1_and_monotone():
    z = np.array([-100.0, -1.0, 0.0, 1.0, 100.0])
    s = _sigmoid(z)
    assert np.all(s >= 0.0) and np.all(s <= 1.0)
    assert np.all(np.diff(s) > 0.0)  # strictly increasing for increasing z


def test_predict_proba_before_fit_raises():
    clf = LogisticRegression()
    with pytest.raises(ValueError, match="not been trained|fit"):
        clf.predict_proba(np.array([[0.0], [1.0]]))


def test_fit_requires_binary_labels():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 2])  # 3 classes -> should raise
    clf = LogisticRegression()
    with pytest.raises(ValueError, match="exactly two unique classes"):
        clf.fit(X, y)


def test_fit_predict_on_separable_data_high_accuracy():
    # Linearly separable: class 0 near -2, class 1 near +2
    X = np.array([[-3.0], [-2.0], [-1.5], [1.5], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])

    clf = LogisticRegression(fit_intercept=True, ridge=0.0)
    clf.fit(X, y, n_epochs=200, tol=1e-10)

    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0],)
    assert np.all((proba >= 0.0) & (proba <= 1.0))

    pred = clf.predict(X)
    acc = (pred == y).mean()
    assert acc >= 0.95


def test_predict_threshold_changes_output():
    X = np.array([[-1.0], [0.0], [1.0]])
    y = np.array([0, 0, 1])

    clf = LogisticRegression()
    clf.fit(X, y, n_epochs=200)

    pred_lo = clf.predict(X, threshold=0.1)
    pred_hi = clf.predict(X, threshold=0.9)

    # With a very low threshold, you should predict at least as many 1s as with a high threshold
    assert pred_lo.sum() >= pred_hi.sum()


def test_feature_mismatch_in_predict_proba_raises():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])

    clf = LogisticRegression(fit_intercept=True)
    clf.fit(X, y)

    # trained on 1 feature, query has 2 features
    with pytest.raises(ValueError, match="Number of features in X_query"):
        clf.predict_proba(np.array([[1.0, 2.0]]))


def test_score_matches_manual_accuracy():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])

    clf = LogisticRegression()
    clf.fit(X, y, n_epochs=200)

    y_pred = clf.predict(X)
    manual_acc = (y_pred == y).mean()

    # your score() uses your accuracy_score; this should match for 0/1 labels
    assert np.isclose(clf.score(X, y), manual_acc)
