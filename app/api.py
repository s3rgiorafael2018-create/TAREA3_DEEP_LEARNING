"""
API de inferencia (FastAPI) para el pronóstico multisalida de BTC/USD.

Por cada horizonte H ∈ {7, 14, 21, 28} se carga la mejor MLP encontrada
(``model_h{H}.keras``), sus scalers ``{"x", "y"}`` (``scalers_h{H}.joblib``) y sus
metadatos (``meta_h{H}.json``: número de lags y normalización por ventana).

Inferencia con ``window_norm = "returns"`` (igual que ``src/trainer/scaling.py``):

    r      = lags / x_t - 1            # x_t = último precio de la ventana
    y_esc  = modelo(scaler_x(r))
    precio = (scaler_y⁻¹(y_esc) + 1) · x_t

Ejecutar desde la raíz del proyecto:  ``uvicorn app.api:app --port 8000``
"""

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402

from app.schemas import VALID_HORIZONS, ModelInfo, PredictionResponse, TimeSeriesData  # noqa: E402

ARTIFACTS_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent))


def load_artifacts(directory: Path = ARTIFACTS_DIR) -> dict:
    """Carga modelo, scalers y metadatos de cada horizonte."""
    bundle = {}
    for H in VALID_HORIZONS:
        meta = json.loads((directory / f"meta_h{H}.json").read_text(encoding="utf-8"))
        scalers = joblib.load(directory / f"scalers_h{H}.joblib")
        model = tf.keras.models.load_model(directory / f"model_h{H}.keras", compile=False)
        n_lags = int(scalers["x"].n_features_in_)
        if model.input_shape[1] != n_lags or model.output_shape[1] != H:
            raise RuntimeError(f"Artefactos inconsistentes para H={H}")
        bundle[H] = {"model": model, "x": scalers["x"], "y": scalers["y"], "meta": meta, "n_lags": n_lags,
                     "window_norm": meta.get("window_norm", "none")}
    return bundle


ARTIFACTS = load_artifacts()

app = FastAPI(
    title="Pronóstico multisalida BTC/USD (MLP Keras)",
    description="Recibe los últimos precios de cierre diarios y devuelve H precios pronosticados (H = 7, 14, 21 o 28).",
    version="1.0.0",
)


def forecast(lags: list[float], H: int) -> list[float]:
    """Pronóstico en USD de los próximos H días a partir de una ventana de lags."""
    art = ARTIFACTS[H]
    x = np.asarray(lags, dtype=np.float64).reshape(1, -1)
    if x.shape[1] != art["n_lags"]:
        raise HTTPException(
            status_code=422,
            detail=f"Para horizon={H} se esperaban {art['n_lags']} lags, se recibieron {x.shape[1]}",
        )
    ref = x[:, -1:] if art["window_norm"] == "returns" else None
    feats = x / ref - 1.0 if ref is not None else x
    y_scaled = art["model"](art["x"].transform(feats), training=False).numpy()
    y = art["y"].inverse_transform(y_scaled)
    if ref is not None:
        y = (y + 1.0) * ref
    return [float(v) for v in y[0]]


@app.get("/")
def root():
    return {"message": "API de pronóstico BTC/USD. Ver /docs, /health, /models y POST /predict."}


@app.get("/health")
def health():
    return {"status": "ok", "horizons": list(VALID_HORIZONS)}


@app.get("/models", response_model=list[ModelInfo])
def models_info():
    """Número de lags que espera cada horizonte y arquitectura desplegada."""
    out = []
    for H, art in ARTIFACTS.items():
        m = art["meta"]
        out.append(ModelInfo(horizon=H, n_lags=art["n_lags"], arquitectura=str(m.get("arquitectura")),
                             dropout_mask=str(m.get("dropout_mask")), window_norm=art["window_norm"],
                             holdout_MAPE=m.get("MAPE"), holdout_RMSE=m.get("RMSE")))
    return out


@app.post("/predict", response_model=PredictionResponse)
def predict(data: TimeSeriesData):
    """Devuelve ``horizon`` precios de cierre pronosticados (USD) para t+1 ... t+H."""
    return PredictionResponse(horizon=data.horizon, prediction=forecast(data.lags, data.horizon))
