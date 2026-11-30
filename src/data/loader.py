"""Carga y validación del CSV diario de BTC/USD."""
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["load_btc", "add_features", "load_prepared"]

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "btc_1d_data_2018_to_2025.csv"


def load_btc(path: str | Path = RAW_CSV) -> pd.DataFrame:
    """Lee el CSV, estandariza columnas a minúscula, indexa por fecha y valida integridad."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df.columns = [c.lower() for c in df.columns]
    df = df[["date", "open", "high", "low", "close", "volume"]].sort_values("date").set_index("date")

    if df.index.duplicated().any():
        raise ValueError("Fechas duplicadas en la serie.")
    gaps = df.index.to_series().diff().dropna() != pd.Timedelta(days=1)
    if gaps.any():
        raise ValueError(f"Hay {int(gaps.sum())} saltos distintos de 1 día.")
    if df.isna().any().any():
        raise ValueError("Hay valores faltantes.")
    return df


def add_features(df: pd.DataFrame, vol_window: int = 30) -> pd.DataFrame:
    """Agrega log-retornos, retornos al cuadrado y volatilidad rolling anualizada (solo inspección)."""
    out = df.copy()
    out["log_returns"] = np.log(out["close"] / out["close"].shift(1))
    out["squared_returns"] = out["log_returns"] ** 2
    out[f"vol_{vol_window}d_ann"] = out["log_returns"].rolling(vol_window).std() * np.sqrt(365)
    return out


def load_prepared(processed_dir: str | Path = ROOT / "data" / "processed"):
    """Lee la partición generada en la libreta / ``scripts/make_split.py``.

    Returns:
        ``(values, dates, n_cv)``: cierre en USD de CV + hold-out concatenados (orden temporal),
        sus fechas y la longitud del tramo CV. Es exactamente lo que reciben el trainer y la búsqueda.
    """
    p = Path(processed_dir)
    cv = pd.read_csv(p / "btc_cv.csv", parse_dates=["date"])
    ho = pd.read_csv(p / "btc_holdout.csv", parse_dates=["date"])
    values = np.concatenate([cv["close"].to_numpy(float), ho["close"].to_numpy(float)])
    dates = np.concatenate([cv["date"].to_numpy(), ho["date"].to_numpy()])
    return values, dates, len(cv)
