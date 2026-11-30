import numpy as np
import pytest

from src.cv.splits import get_folds, get_splits_raw
from src.data.windows import holdout_windows_idx, make_windows_idx

N = 400


@pytest.mark.parametrize("strategy", ["forwardChaining", "groupKFold", "kFold"])
def test_raw_wrapper_accepts_professor_keywords(strategy):
    X, y, Xcv, ycv = get_splits_raw(strategy, np.arange(N), n_steps_input=7, n_steps_forecast=14, n_steps_jump=1)
    k = sorted(X)[0]
    assert X[k].shape[1] == 7 and y[k].shape[1] == 14 and Xcv[k].shape[1] == 7


@pytest.mark.parametrize("strategy", ["forwardChaining", "groupKFold", "kFold"])
@pytest.mark.parametrize("L,H", [(7, 7), (7, 28), (28, 14)])
def test_folds_are_valid_windows(strategy, L, H):
    folds = get_folds(strategy, N, L, H)
    assert len(folds) == 5
    for f in folds:
        assert len(f.X_tr) > 0 and len(f.X_val) > 0
        for X, y in ((f.X_tr, f.y_tr), (f.X_val, f.y_val)):
            assert X.shape[1] == L and y.shape[1] == H
            assert np.all(np.diff(X, axis=1) == 1) and np.all(y[:, 0] == X[:, -1] + 1)
            assert y.max() < N


@pytest.mark.parametrize("L,H", [(7, 7), (7, 28), (28, 28)])
def test_forward_chaining_has_no_leakage_and_is_causal(L, H):
    for f in get_folds("forwardChaining", N, L, H):
        assert f.leakage == 0.0
        assert f.y_val.min() > max(f.X_tr.max(), f.y_tr.max())


def test_forward_chaining_train_expands():
    sizes = [len(f.X_tr) for f in get_folds("forwardChaining", N, 7, 7)]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]


def test_group_kfold_leaks_future():
    """Documenta la limitación: el input de train contiene targets de validación."""
    assert np.mean([f.leakage for f in get_folds("groupKFold", N, 7, 7)]) > 0.5


def test_holdout_windows_targets_inside_holdout():
    n_cv, n_hold, L, H = 300, 60, 14, 28
    X, y = holdout_windows_idx(n_cv, n_hold, L, H)
    assert y.min() == n_cv and y.max() == n_cv + n_hold - 1
    assert X.min() == n_cv - L


def test_make_windows_shapes():
    X, y = make_windows_idx(50, 7, 7)
    assert X.shape == (37, 7) and y.shape == (37, 7)
