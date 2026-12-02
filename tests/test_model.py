import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.models.mlp_keras import build_mlp  # noqa: E402


@pytest.mark.parametrize("H", [7, 14, 21, 28])
def test_mlp_multioutput_shape(H):
    m = build_mlp((32, 16), (True, False), input_dim=14, n_outputs=H)
    assert m.output_shape == (None, H)
    assert m.predict(np.random.rand(5, 14), verbose=0).shape == (5, H)


def test_dropout_layers_follow_mask():
    m = build_mlp((32, 32, 32), (True, False, True), 7, 7)
    kinds = [type(layer).__name__ for layer in m.layers]
    assert kinds == ["Dense", "Dropout", "Dense", "Dense", "Dropout", "Dense"]


# --- Artefactos desplegados en app/ (estilo del enunciado) -----------------------------------
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402

APP_DIR = Path(__file__).resolve().parents[1] / "app"
HORIZONS = [7, 14, 21, 28]


def _load(H):
    return tf.keras.models.load_model(APP_DIR / f"model_h{H}.keras", compile=False)


@pytest.mark.parametrize("H", HORIZONS)
def test_model_prediction_shape(H):
    model = _load(H)
    n_lags = model.input_shape[1]
    X_test = np.random.rand(5, n_lags)
    y_pred = model.predict(X_test, verbose=0)
    assert y_pred.shape == (5, H)


@pytest.mark.parametrize("H", HORIZONS)
def test_prediction_values(H):
    model = _load(H)
    n_lags = model.input_shape[1]
    X = np.random.rand(1, n_lags)
    y_pred = model.predict(X, verbose=0)[0]
    assert len(y_pred) == H
    assert all(isinstance(v, (float, np.floating)) for v in y_pred)
    assert np.all(np.isfinite(y_pred))


@pytest.mark.parametrize("H", HORIZONS)
def test_artifacts_consistent(H):
    """Modelo, scalers y meta coinciden en número de lags y salidas."""
    model = _load(H)
    scalers = joblib.load(APP_DIR / f"scalers_h{H}.joblib")
    meta = json.loads((APP_DIR / f"meta_h{H}.json").read_text(encoding="utf-8"))
    assert set(scalers) == {"x", "y"}
    assert model.input_shape[1] == scalers["x"].n_features_in_ == meta["lag"]
    assert model.output_shape[1] == scalers["y"].n_features_in_ == meta["H"] == H
