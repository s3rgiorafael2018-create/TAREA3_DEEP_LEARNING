"""
signature
=========

Firma de los parámetros que **cambian el resultado** de un entrenamiento. Se guarda en cada
fila de resultados y la reanudación solo reutiliza filas con la misma firma (como brent, que
filtra por todos los parámetros). ``steps_per_execution`` no entra: no cambia el resultado.
"""

import hashlib
import json

__all__ = ["run_signature", "TRAIN_KEYS", "SPLIT_KEYS"]

TRAIN_KEYS = ("max_epochs", "batch_size", "patience", "tolerance", "es_val_frac", "dropout_rate", "seed", "refit_full", "window_norm")
SPLIT_KEYS = ("holdout_frac", "n_steps_jump", "n_blocks", "fc_warmup_frac")


def run_signature(cfg, *extra_keys: str, exclude: tuple[str, ...] = (), **extra) -> str:
    """Hash corto (10 hex) de ``TRAIN_KEYS + SPLIT_KEYS + extra_keys`` (menos ``exclude``) más ``extra``."""
    keys = tuple(k for k in TRAIN_KEYS + SPLIT_KEYS + tuple(extra_keys) if k not in exclude)
    payload = {k: getattr(cfg, k) for k in keys if hasattr(cfg, k)}
    payload.update(extra)
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]
