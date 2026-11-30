"""
metrics
=======

Métricas obligatorias (sección 6) **en escala original (USD)**, por paso del horizonte
``h = 1..H`` y agregadas (promedio sobre h).
"""

import numpy as np
import pandas as pd

__all__ = ["per_step_metrics", "summary_metrics", "METRICS"]

METRICS = ("MAPE", "MAE", "RMSE", "MSE")


def per_step_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Tabla ``h × {MAPE(%), MAE, RMSE, MSE}`` para matrices ``(n, H)``."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape or y_true.ndim != 2:
        raise ValueError(f"Formas incompatibles: {y_true.shape} vs {y_pred.shape}")
    err = y_true - y_pred
    mse = np.mean(err**2, axis=0)
    df = pd.DataFrame(
        {
            "MAPE": 100 * np.mean(np.abs(err) / np.abs(y_true), axis=0),
            "MAE": np.mean(np.abs(err), axis=0),
            "RMSE": np.sqrt(mse),
            "MSE": mse,
        },
        index=pd.Index(np.arange(1, y_true.shape[1] + 1), name="h"),
    )
    return df


def summary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Promedio sobre los pasos h de cada métrica (RMSE = media de los RMSE por paso, como el borrador)."""
    return per_step_metrics(y_true, y_pred).mean().to_dict()
