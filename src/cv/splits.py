"""
splits
======

Las tres estrategias de ``tsxv.splitTrainVal`` (paquete pip ``timeseries-cv``).

Hallazgos sobre tsxv 0.1.5 que motivan este módulo (ver docs/ESPECIFICACION.md §9):

* La firma real es **posicional**: ``f(sequence, numInputs, numOutputs, numJumps)``.
  ``get_splits_raw`` expone la interfaz del profesor (``n_steps_input`` …) y la traduce.
* ``forwardChaining`` y ``kFold`` devuelven ~N folds con **una sola** ventana de
  validación cada uno. Para poder calcular BDS por fold y entrenar en tiempo razonable
  se agrupan en ``n_blocks`` bloques contiguos (``get_folds``):

  - **forwardChaining por bloques**: se descarta un ``warmup`` inicial; el train del bloque
    es el train tsxv de su primer fold (ventana expansiva) y la validación la unión de las
    ventanas de validación del bloque. Se **purgan** (embargo) las ventanas de validación cuyo
    target se solape con el train.
  - **kFold por bloques**: validación = bloque contiguo de ventanas; train = ventanas tsxv
    anteriores al bloque + posteriores a él (misma regla que tsxv). No se purga: el solape
    con el futuro es la limitación que el profesor pide discutir.
  - **groupKFold**: tsxv ya entrega 5 folds; se usan tal cual.

Se llama a tsxv sobre ``np.arange(n)`` (enteros): así cada fold queda en índices de la
serie, lo que permite recuperar fechas y medir la fuga (``leakage_fraction``).
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from tsxv.splitTrainVal import (
    split_train_val_forwardChaining,
    split_train_val_groupKFold,
    split_train_val_kFold,
)

__all__ = ["SPLIT_FUNCTIONS", "Fold", "get_splits_raw", "get_folds", "leakage_fraction"]

SPLIT_FUNCTIONS = {
    "groupKFold": split_train_val_groupKFold,
    "forwardChaining": split_train_val_forwardChaining,
    "kFold": split_train_val_kFold,
}


@dataclass
class Fold:
    """Un fold expresado en índices de la serie.

    Attributes:
        k: número de fold (0..K-1).
        X_tr, y_tr: índices de train, formas ``(n_tr, L)`` y ``(n_tr, H)``.
        X_val, y_val: índices de validación, formas ``(n_val, L)`` y ``(n_val, H)``.
        n_purged: ventanas de validación descartadas por embargo (solo FC).
    """

    k: int
    X_tr: np.ndarray
    y_tr: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    n_purged: int = 0

    @property
    def leakage(self) -> float:
        """Fracción de índices-target de validación que también aparecen en train."""
        return leakage_fraction(self)


def get_splits_raw(strategy: str, timeSeries, n_steps_input: int, n_steps_forecast: int, n_steps_jump: int = 1):
    """Interfaz del borrador del profesor → llamada posicional real de tsxv.

    Returns:
        ``X, y, Xcv, ycv``: diccionarios ``{fold: array}`` tal como los devuelve tsxv.
    """
    if strategy not in SPLIT_FUNCTIONS:
        raise ValueError(f"Estrategia desconocida: {strategy}. Opciones: {list(SPLIT_FUNCTIONS)}")
    return SPLIT_FUNCTIONS[strategy](np.asarray(timeSeries), n_steps_input, n_steps_forecast, n_steps_jump)


def _cat(arrays: list[np.ndarray], width: int) -> np.ndarray:
    arrays = [a for a in arrays if len(a)]
    return np.concatenate(arrays) if arrays else np.empty((0, width), dtype=np.int64)


def _blocks(keys: list[int], n_blocks: int) -> list[np.ndarray]:
    return [b for b in np.array_split(np.asarray(keys), n_blocks) if len(b)]


def _forward_chaining_blocks(n, L, H, jump, n_blocks, warmup_frac) -> list[Fold]:
    X, y, Xcv, ycv = get_splits_raw("forwardChaining", np.arange(n, dtype=np.int32), L, H, jump)
    keys = sorted(X)
    keys = keys[int(len(keys) * warmup_frac):]
    folds = []
    for b, blk in enumerate(_blocks(keys, n_blocks)):
        k0 = int(blk[0])
        X_tr, y_tr = X[k0].astype(np.int64), y[k0].astype(np.int64)
        X_val = _cat([Xcv[int(k)] for k in blk], L).astype(np.int64)
        y_val = _cat([ycv[int(k)] for k in blk], H).astype(np.int64)
        train_max = max(X_tr.max(), y_tr.max())
        keep = y_val.min(axis=1) > train_max  # embargo: target de val estrictamente posterior al train
        folds.append(Fold(b, X_tr, y_tr, X_val[keep], y_val[keep], n_purged=int((~keep).sum())))
    return folds


def _kfold_blocks(n, L, H, jump, n_blocks) -> list[Fold]:
    X, y, Xcv, ycv = get_splits_raw("kFold", np.arange(n, dtype=np.int32), L, H, jump)
    keys = sorted(X)
    folds = []
    for b, blk in enumerate(_blocks(keys, n_blocks)):
        k0, k1 = int(blk[0]), int(blk[-1])
        X_val = _cat([Xcv[int(k)] for k in blk], L).astype(np.int64)
        y_val = _cat([ycv[int(k)] for k in blk], H).astype(np.int64)
        val_start, val_end = Xcv[k0][0, 0], Xcv[k1][0, -1] + 1  # rango de inputs de val (regla tsxv)
        before = X[k0][:, 0] < val_start
        after = X[k1][:, 0] >= val_end
        X_tr = np.concatenate([X[k0][before], X[k1][after]]).astype(np.int64)
        y_tr = np.concatenate([y[k0][before], y[k1][after]]).astype(np.int64)
        folds.append(Fold(b, X_tr, y_tr, X_val, y_val))
    return folds


def _group_kfold(n, L, H, jump) -> list[Fold]:
    X, y, Xcv, ycv = get_splits_raw("groupKFold", np.arange(n, dtype=np.int32), L, H, jump)
    return [
        Fold(int(k), X[k].astype(np.int64), y[k].astype(np.int64), Xcv[k].astype(np.int64), ycv[k].astype(np.int64))
        for k in sorted(X)
    ]


@lru_cache(maxsize=64)
def _get_folds_cached(strategy, n, L, H, j, n_blocks, fc_warmup_frac) -> tuple:
    if strategy == "forwardChaining":
        return tuple(_forward_chaining_blocks(n, L, H, j, n_blocks, fc_warmup_frac))
    if strategy == "kFold":
        return tuple(_kfold_blocks(n, L, H, j, n_blocks))
    if strategy == "groupKFold":
        return tuple(_group_kfold(n, L, H, j))
    raise ValueError(f"Estrategia desconocida: {strategy}")


def get_folds(
    strategy: str,
    n: int,
    n_steps_input: int,
    n_steps_forecast: int,
    n_steps_jump: int = 1,
    n_blocks: int = 5,
    fc_warmup_frac: float = 0.5,
) -> list[Fold]:
    """Folds (en índices) para una estrategia sobre una serie CV de longitud ``n``.

    Args:
        strategy: ``"forwardChaining"``, ``"groupKFold"`` o ``"kFold"``.
        n: longitud de la serie CV (sin hold-out).
        n_steps_input: lags L. n_steps_forecast: horizonte H. n_steps_jump: salto tsxv.
        n_blocks: bloques para FC y KF. fc_warmup_frac: folds FC iniciales solo de train.
    """
    # Caché: tsxv es O(N²) en memoria/tiempo para FC y KF; se calcula una vez por combinación.
    return list(_get_folds_cached(strategy, int(n), int(n_steps_input), int(n_steps_forecast),
                                  int(n_steps_jump), int(n_blocks), float(fc_warmup_frac)))


def leakage_fraction(fold: Fold) -> float:
    """Fracción de índices-target de validación que aparecen en el train (inputs o targets)."""
    if len(fold.y_val) == 0:
        return 0.0
    seen = np.zeros(int(max(fold.X_tr.max(), fold.y_tr.max(), fold.y_val.max())) + 1, dtype=bool)
    seen[fold.X_tr.ravel()] = True
    seen[fold.y_tr.ravel()] = True
    v = np.unique(fold.y_val.ravel())
    return float(seen[v].mean())
