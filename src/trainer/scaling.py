"""
scaling
=======

Escalado por fold con **fit solo en la parte de ajuste del train** (sección 3). Igual que el
borrador: un ``StandardScaler`` para X (L columnas) y otro para y (H columnas).

Con early stopping, el train del fold se divide en ``fit`` (80 %) y ``es`` (20 % final,
monitoreo). Los scalers se ajustan solo con ``fit`` (como brent) y transforman todo lo demás.
"""

from dataclasses import dataclass, field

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
    window_norm: str = "none"
    refs: dict = field(default_factory=dict)

    def inverse_y(self, y_scaled: np.ndarray, part: str | None = None) -> np.ndarray:
        """Vuelve a USD. Con ``window_norm="returns"`` hay que indicar la parte
        (``"tr"``, ``"fit"``, ``"es"``, ``"val"`` o ``"hold"``) para recuperar el último precio de cada ventana."""
        u = self.scaler_y.inverse_transform(y_scaled)
        if self.window_norm == "none":
            return u
        if self.refs.get(part) is None:
            raise ValueError(f"inverse_y necesita part en {sorted(self.refs)} cuando window_norm='{self.window_norm}'.")
        return (u + 1.0) * self.refs[part]


def scale_fold(
    values: np.ndarray,
    X_tr_idx: np.ndarray,
    y_tr_idx: np.ndarray,
    X_val_idx: np.ndarray | None = None,
    y_val_idx: np.ndarray | None = None,
    X_hold_idx: np.ndarray | None = None,
    y_hold_idx: np.ndarray | None = None,
    es_frac: float | None = 0.2,
    window_norm: str = "none",
) -> ScaledFold:
    """Parte el train para early stopping (si ``es_frac``), ajusta scalers con la parte de ajuste y transforma todo."""
    if es_frac:
        Xf_idx, yf_idx, Xe_idx, ye_idx = early_stopping_split(X_tr_idx, y_tr_idx, es_frac)
        n_purged = len(X_tr_idx) - len(Xf_idx) - len(Xe_idx)
    else:
        Xf_idx, yf_idx, Xe_idx, ye_idx, n_purged = X_tr_idx, y_tr_idx, None, None, 0
    if window_norm not in ("none", "returns"):
        raise ValueError(f"window_norm desconocido: {window_norm}")

    def ref(X_idx):
        """Último precio observado de cada ventana (columna), o None si no hay normalización."""
        if window_norm == "none" or X_idx is None or len(X_idx) == 0:
            return None
        return gather(values, X_idx[:, -1])[:, None]

    def raw(idx, X_idx):
        r = ref(X_idx)
        a = gather(values, idx)
        return a if r is None else a / r - 1.0

    sx = StandardScaler().fit(raw(Xf_idx, Xf_idx))
    sy = StandardScaler().fit(raw(yf_idx, Xf_idx))

    def tx(idx):
        return None if idx is None or len(idx) == 0 else sx.transform(raw(idx, idx))

    def ty(idx, X_idx):
        return None if idx is None or len(idx) == 0 else sy.transform(raw(idx, X_idx))

    refs = {"tr": ref(X_tr_idx), "fit": ref(Xf_idx), "es": ref(Xe_idx), "val": ref(X_val_idx), "hold": ref(X_hold_idx)}

    return ScaledFold(
        tx(X_tr_idx), ty(y_tr_idx, X_tr_idx), tx(Xf_idx), ty(yf_idx, Xf_idx), tx(Xe_idx), ty(ye_idx, Xe_idx),
        tx(X_val_idx), ty(y_val_idx, X_val_idx), tx(X_hold_idx), ty(y_hold_idx, X_hold_idx), sx, sy,
        n_es=0 if Xe_idx is None else len(Xe_idx), n_es_purged=n_purged,
        window_norm=window_norm, refs=refs,
    )
