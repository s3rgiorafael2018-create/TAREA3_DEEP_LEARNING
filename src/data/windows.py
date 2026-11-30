"""
windows
=======

Ventanas deslizantes (lags → targets multi-step) expresadas como **índices** sobre la
serie completa (CV + hold-out). Trabajar con índices permite recuperar las fechas de
cada target para las gráficas y verificar fugas de información.
"""

import numpy as np

__all__ = ["make_windows_idx", "holdout_windows_idx", "gather"]


def make_windows_idx(n: int, n_in: int, n_out: int, jump: int = 1, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Índices de todas las ventanas (X: ``n_in`` lags, y: ``n_out`` pasos) dentro de ``[start, n)``.

    Returns:
        (X_idx, y_idx) con formas ``(m, n_in)`` y ``(m, n_out)``.
    """
    starts = np.arange(start, n - n_in - n_out + 1, jump)
    X_idx = starts[:, None] + np.arange(n_in)[None, :]
    y_idx = starts[:, None] + n_in + np.arange(n_out)[None, :]
    return X_idx, y_idx


def holdout_windows_idx(n_cv: int, n_hold: int, n_in: int, n_out: int, jump: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Ventanas cuyo **target cae completo en el hold-out**.

    Los lags pueden tomar los últimos ``n_in`` días del tramo CV: son precios reales
    observados antes del hold-out, no predicciones, así que no hay fuga.
    """
    X_idx, y_idx = make_windows_idx(n_cv + n_hold, n_in, n_out, jump, start=n_cv - n_in)
    return X_idx, y_idx


def gather(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``values[idx]`` en ``float64`` (atajo legible)."""
    return np.asarray(values, dtype=np.float64)[idx]
