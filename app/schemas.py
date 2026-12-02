"""Modelos Pydantic de la API de pronóstico BTC/USD."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

VALID_HORIZONS = (7, 14, 21, 28)
Horizon = Literal[7, 14, 21, 28]


class TimeSeriesData(BaseModel):
    """Petición a ``POST /predict``.

    ``lags`` son los últimos precios de cierre diarios (USD) en orden cronológico:
    el primero es el más antiguo y el último es el precio más reciente (x_t).
    La cantidad de lags depende del horizonte (ver ``GET /models``).
    """

    model_config = ConfigDict(json_schema_extra={
        "example": {
            "lags": [94000.0, 94500.0, 95100.0, 96200.0, 95800.0, 97000.0, 96500.0,
                     97300.0, 98100.0, 97600.0, 98900.0, 99400.0, 98800.0, 100200.0],
            "horizon": 7,
        }
    })

    lags: list[float] = Field(..., min_length=1, description="Precios de cierre (USD), del más antiguo al más reciente")
    horizon: Horizon = Field(7, description="Horizonte de predicción en días: 7, 14, 21 o 28")

    @field_validator("lags")
    @classmethod
    def lags_positivos(cls, v: list[float]) -> list[float]:
        # El modelo trabaja con x / x_t - 1: los precios deben ser finitos y > 0.
        if any(not math.isfinite(x) or x <= 0 for x in v):
            raise ValueError("todos los lags deben ser precios finitos y mayores que 0")
        return v


class PredictionResponse(BaseModel):
    """Respuesta de ``POST /predict``: H precios de cierre pronosticados (USD), t+1 ... t+H."""

    horizon: Horizon
    prediction: list[float]


class ModelInfo(BaseModel):
    """Metadatos del modelo desplegado para un horizonte."""

    horizon: Horizon
    n_lags: int
    arquitectura: str
    dropout_mask: str
    window_norm: str
    holdout_MAPE: float | None = None
    holdout_RMSE: float | None = None
