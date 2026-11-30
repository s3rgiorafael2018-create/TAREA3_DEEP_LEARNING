"""
scaling
=======

Escalado por fold con **fit solo en la parte de ajuste del train** (sección 3). Igual que el
borrador: un ``StandardScaler`` para X (L columnas) y otro para y (H columnas).

Con early stopping, el train del fold se divide en ``fit`` (80 %) y ``es`` (20 % final,
monitoreo). Los scalers se ajustan solo con ``fit`` (como brent) y transforman todo lo demás.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.data.windows import gather
from src.trainer.early_stopping import early_stopping_split

__all__ = ["ScaledFold", "scale_fold"]


@dataclass
class ScaledFold:
    """Arrays escalados de un fold + scalers.

    ``X_tr/y_tr`` = train completo del fold (para reportar predicciones de train);
    ``X_fit/y_fit`` y ``X_es/y_es`` = partes de ajuste y de monitoreo del early stopping.
    """

    X_tr: np.ndarray
    y_tr: np.ndarray
    X_fit: np.ndarray
    y_fit: np.ndarray
    X_es: np.ndarray | None
    y_es: np.ndarray | None
    X_val: np.ndarray | None
    y_val: np.ndarray | None
    X_hold: np.ndarray | None
    y_hold: np.ndarray | None
    scaler_x: StandardScaler
    scaler_y: StandardScaler
    n_es: int = 0
    n_es_purged: int = 0

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        """Vuelve a USD."""
        return self.scaler_y.inverse_transform(y_scaled)


def scale_fold(
    values: np.ndarray,
    X_tr_idx: np.ndarray,
    y_tr_idx: np.ndarray,
    X_val_idx: np.ndarray | None = None,
    y_val_idx: np.ndarray | None = None,
    X_hold_idx: np.ndarray | None = None,
    y_hold_idx: np.ndarray | None = None,
    es_frac: float | None = 0.2,
) -> ScaledFold:
    """Parte el train para early stopping (si ``es_frac``), ajusta scalers con la parte de ajuste y transforma todo."""
    if es_frac:
        Xf_idx, yf_idx, Xe_idx, ye_idx = early_stopping_split(X_tr_idx, y_tr_idx, es_frac)
        n_purged = len(X_tr_idx) - len(Xf_idx) - len(Xe_idx)
    else:
        Xf_idx, yf_idx, Xe_idx, ye_idx, n_purged = X_tr_idx, y_tr_idx, None, None, 0
    sx = StandardScaler().fit(gather(values, Xf_idx))
    sy = StandardScaler().fit(gather(values, yf_idx))

    def tx(idx):
        return None if idx is None or len(idx) == 0 else sx.transform(gather(values, idx))

    def ty(idx):
        return None if idx is None or len(idx) == 0 else sy.transform(gather(values, idx))

    return ScaledFold(
        tx(X_tr_idx), ty(y_tr_idx), tx(Xf_idx), ty(yf_idx), tx(Xe_idx), ty(ye_idx),
        tx(X_val_idx), ty(y_val_idx), tx(X_hold_idx), ty(y_hold_idx), sx, sy,
        n_es=0 if Xe_idx is None else len(Xe_idx), n_es_purged=n_purged,
    )
