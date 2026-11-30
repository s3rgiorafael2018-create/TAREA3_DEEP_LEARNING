import numpy as np

from src.cv.splits import get_folds
from src.data.windows import gather, holdout_windows_idx
from src.trainer.scaling import scale_fold

VALUES = np.linspace(1, 1000, 600) ** 1.5  # tendencia: si el val/hold-out se colara en el fit, la media cambiaría


def test_scaler_fit_only_on_fit_part_of_fold_train():
    f = get_folds("forwardChaining", 540, 14, 7)[-1]
    Xh, yh = holdout_windows_idx(540, 60, 14, 7)
    sf = scale_fold(VALUES, f.X_tr, f.y_tr, f.X_val, f.y_val, Xh, yh, es_frac=0.2)
    n_fit = len(sf.X_fit)
    order = np.argsort(f.X_tr[:, 0])
    # fit = primeras ventanas cronológicas del train (sin el 20 % de monitoreo, ni val, ni hold-out)
    fit_X = gather(VALUES, f.X_tr[order][:n_fit])
    np.testing.assert_allclose(sf.scaler_x.mean_, fit_X.mean(axis=0))
    assert sf.scaler_x.mean_.max() < VALUES[f.X_val.min()]


def test_scaler_refit_uses_whole_train_and_only_transforms_val_and_holdout():
    f = get_folds("forwardChaining", 540, 14, 7)[-1]
    Xh, yh = holdout_windows_idx(540, 60, 14, 7)
    sf = scale_fold(VALUES, f.X_tr, f.y_tr, f.X_val, f.y_val, Xh, yh, es_frac=None)
    np.testing.assert_allclose(sf.scaler_y.mean_, gather(VALUES, f.y_tr).mean(axis=0))
    np.testing.assert_allclose(sf.X_val, sf.scaler_x.transform(gather(VALUES, f.X_val)))
    np.testing.assert_allclose(sf.X_hold, sf.scaler_x.transform(gather(VALUES, Xh)))
    assert sf.X_hold.mean() > 1  # el hold-out queda fuera del rango del train (no se reajustó)
