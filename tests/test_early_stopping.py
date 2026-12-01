import numpy as np
import pytest

from src.cv.splits import get_folds
from src.data.windows import make_windows_idx
from src.trainer.early_stopping import early_stopping_split


@pytest.mark.parametrize("strategy", ["forwardChaining", "groupKFold", "kFold"])
@pytest.mark.parametrize("L,H", [(7, 7), (7, 28), (28, 14)])
def test_es_split_is_chronological_and_purged(strategy, L, H):
    for f in get_folds(strategy, 400, L, H):
        Xf, yf, Xe, ye = early_stopping_split(f.X_tr, f.y_tr, 0.2)
        assert len(Xe) == round(len(f.X_tr) * 0.2)
        # nada de la parte de ajuste toca los targets de monitoreo
        assert max(Xf.max(), yf.max()) < ye.min()


def test_es_split_sizes():
    X, y = make_windows_idx(200, 7, 7)
    Xf, yf, Xe, ye = early_stopping_split(X, y, 0.2)
    purged = len(X) - len(Xf) - len(Xe)
    assert 0 < purged <= 7  # embargo: a lo sumo H ventanas


def test_train_mlp_stops_early_and_restores_best():
    pytest.importorskip("tensorflow")
    from src.models.mlp_keras import train_mlp

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 7)).astype("float32")
    y = rng.normal(size=(300, 7)).astype("float32")  # ruido: el monitoreo deja de mejorar pronto
    model, info = train_mlp((16,), (False,), X[:200], y[:200], X[200:250], y[200:250], X[250:], y[250:],
                            max_epochs=200, patience=3, tolerance=1e-4, batch_size=32)
    assert info["converged"] and info["epochs_run"] < 200
    assert info["epochs_run"] == info["best_epoch"] + 3
    assert len(info["val_curve"]) == len(info["train_curve"]) == info["epochs_run"]
    restored = float(np.sqrt(np.mean((model.predict(X[200:250], verbose=0) - y[200:250]) ** 2)))
    assert restored == pytest.approx(info["es_curve"][info["best_epoch"] - 1], rel=1e-3)


@pytest.mark.parametrize("spe", [1, 32])
def test_train_mlp_works_even_if_keras_logs_are_empty(spe):
    """Keras 3.5 deja `logs` vacío con steps_per_execution > 1: el early stopping no debe depender de ellos."""
    pytest.importorskip("tensorflow")
    from src.models.mlp_keras import train_mlp

    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(300, 7)).astype("float32"), rng.normal(size=(300, 7)).astype("float32")
    _, info = train_mlp((16,), (True,), X[:200], y[:200], X[200:250], y[200:250], X[250:], y[250:],
                        max_epochs=30, patience=3, steps_per_execution=spe)
    n = info["epochs_run"]
    assert len(info["es_curve"]) == len(info["val_curve"]) == len(info["train_curve_inference"]) == n
    assert 1 <= info["best_epoch"] <= n
