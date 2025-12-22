import numpy as np
import pytest

from ML_CMOR438.processing.postprocessing import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    log_loss,
    mse,
    rmse,
    mae,
    r2_score,
)

# ----------------------------
# Classification metrics
# ----------------------------

def test_accuracy_score_basic():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    assert accuracy_score(y_true, y_pred) == 0.75


def test_precision_recall_f1_binary():
    # positives are label 1
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    # TP=2, FP=1, FN=0
    assert precision_score(y_true, y_pred, average="binary") == pytest.approx(2 / 3)
    assert recall_score(y_true, y_pred, average="binary") == pytest.approx(1.0)
    assert f1_score(y_true, y_pred, average="binary") == pytest.approx(2 * (2/3) * 1.0 / ((2/3) + 1.0))


def test_precision_recall_macro_and_none_multiclass():
    y_true = np.array([0, 1, 2, 2, 1, 0])
    y_pred = np.array([0, 2, 2, 2, 1, 0])

    # per-class:
    # class0: TP=2 FP=0 FN=0 => p=r=1
    # class1: TP=1 FP=0 FN=1 => p=1 r=0.5
    # class2: TP=2 FP=1 FN=0 => p=2/3 r=1
    p_none = precision_score(y_true, y_pred, average=None)
    r_none = recall_score(y_true, y_pred, average=None)
    f_none = f1_score(y_true, y_pred, average=None)

    assert p_none.shape == (3,)
    assert r_none.shape == (3,)
    assert f_none.shape == (3,)

    assert p_none[0] == pytest.approx(1.0)
    assert r_none[1] == pytest.approx(0.5)
    assert p_none[2] == pytest.approx(2/3)

    assert precision_score(y_true, y_pred, average="macro") == pytest.approx(np.mean(p_none))
    assert recall_score(y_true, y_pred, average="macro") == pytest.approx(np.mean(r_none))
    assert f1_score(y_true, y_pred, average="macro") == pytest.approx(np.mean(f_none))


def test_confusion_matrix_basic_with_labels():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 1, 0, 0])
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # rows=true, cols=pred
    # true0: pred0=1, pred1=1
    # true1: pred0=1, pred1=1
    assert np.array_equal(cm, np.array([[1, 1],
                                        [1, 1]]))


def test_roc_auc_score_perfect_and_error_on_single_class():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc_score(y_true, y_score) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        roc_auc_score(np.array([1, 1, 1]), np.array([0.2, 0.3, 0.4]))


def test_log_loss_binary_vector_probs():
    y_true = np.array([0, 1])
    # prob of class 1 for each sample
    y_prob = np.array([0.1, 0.9])
    # expected: mean( -log([0.9, 0.9]) )
    expected = -np.mean(np.log(np.array([0.9, 0.9])))
    assert log_loss(y_true, y_prob) == pytest.approx(expected)


def test_log_loss_raises_if_rows_not_sum_to_one():
    y_true = np.array([0, 1])
    y_prob = np.array([[0.2, 0.2], [0.6, 0.6]])  # rows sum to 0.4 and 1.2
    with pytest.raises(ValueError):
        log_loss(y_true, y_prob)


# ----------------------------
# Regression metrics
# ----------------------------

def test_mse_rmse_mae_basic():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 4.0])
    assert mse(y_true, y_pred) == pytest.approx((1 + 0 + 1) / 3)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt((1 + 0 + 1) / 3))
    assert mae(y_true, y_pred) == pytest.approx((1 + 0 + 1) / 3)


def test_r2_score_perfect_and_constant_y_true_error():
    y_true = np.array([1.0, 2.0, 3.0])
    assert r2_score(y_true, y_true.copy()) == pytest.approx(1.0)

    y_true_const = np.array([2.0, 2.0, 2.0])
    y_pred_bad = np.array([2.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        r2_score(y_true_const, y_pred_bad)

    # constant y_true but perfect predictions => 1.0 by your code
    assert r2_score(y_true_const, y_true_const.copy()) == pytest.approx(1.0)


# ----------------------------
# Validation smoke tests
# ----------------------------

def test_validate_pair_length_mismatch_raises():
    with pytest.raises(ValueError):
        accuracy_score([0, 1], [0])
