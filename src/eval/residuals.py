"""
residuals
=========

Diagnóstico de residuos (sección 7): test BDS sobre los residuos del horizonte 1.

Nota: ``arch`` **no** incluye ``bds`` (el ``from arch.bootstrap import bds`` del borrador
falla); se usa ``statsmodels.tsa.stattools.bds``.
p > 0.05 → no se rechaza iid (buena señal de independencia residual).
"""

import numpy as np
from statsmodels.tsa.stattools import bds

__all__ = ["residuals", "bds_pvalue", "bds_pvalue_h1"]


def residuals(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """``e_t = y_t - ŷ_t``."""
    return np.asarray(y_true, float) - np.asarray(y_pred, float)


def bds_pvalue(resid: np.ndarray, max_dim: int = 2) -> float:
    """p-value BDS para la dimensión de inmersión 2 (NaN si hay muy pocos datos)."""
    resid = np.asarray(resid, float).ravel()
    if len(resid) < 20 or np.allclose(resid.std(), 0):
        return float("nan")
    _, pval = bds(resid, max_dim=max_dim)
    return float(np.atleast_1d(pval)[0])


def bds_pvalue_h1(y_true: np.ndarray, y_pred: np.ndarray, max_dim: int = 2) -> float:
    """BDS sobre los residuos de la primera columna (h = 1)."""
    return bds_pvalue(residuals(y_true[:, 0], y_pred[:, 0]), max_dim=max_dim)
