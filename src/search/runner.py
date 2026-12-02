"""
runner
======

Conecta la grilla con los datos: elige el bloque de la estrategia principal, escala con
su train (también el hold-out, solo para ``holdout_rmse``) y ejecuta ``run_grid``.
"""

import numpy as np
import pandas as pd

from src.config import CFG, Config
from src.cv.splits import get_folds
from src.data.windows import holdout_windows_idx
from src.search.grid import run_grid
from src.trainer.scaling import scale_fold

__all__ = ["search_config", "best_architectures"]


def search_config(
    values: np.ndarray, n_cv: int, L: int, H: int, cfg: Config = CFG, **grid_kwargs
) -> pd.DataFrame:
    """Búsqueda de arquitectura para (L, H) sobre el bloque ``cfg.search_block`` de ``cfg.main_strategy``.

    Args:
        values: serie completa (CV + hold-out) en USD. n_cv: longitud del tramo CV.
    """
    folds = get_folds(cfg.main_strategy, n_cv, L, H, cfg.n_steps_jump, cfg.n_blocks, cfg.fc_warmup_frac)
    fold = folds[cfg.search_block]
    Xh, yh = holdout_windows_idx(n_cv, len(values) - n_cv, L, H)
    sf = scale_fold(values, fold.X_tr, fold.y_tr, fold.X_val, fold.y_val, Xh, yh, es_frac=cfg.es_val_frac,
                    window_norm=cfg.window_norm)
    return run_grid(sf, L, H, cfg=cfg, **grid_kwargs)


def best_architectures(lag_by_H: dict[int, int], cfg: Config = CFG) -> tuple[dict, pd.DataFrame]:
    """Lee ``results/architecture_search_lag{L}_h{H}.csv`` y elige la mejor arquitectura por H.

    Returns:
        ``({H: (arquitectura, dropout_mask)}, tabla resumen)``.
    """
    from src.search.grid import grid_signature, parse_tuple, search_paths, select_best

    sig = grid_signature(cfg)
    arch_map, rows = {}, []
    for H, L in sorted(lag_by_H.items()):
        df = pd.read_csv(search_paths(L, H, cfg.results_dir)[0])
        df = df[df["signature"] == sig]  # solo candidatos entrenados con los parámetros actuales
        if df.empty:
            raise ValueError(f"No hay resultados de la grilla para L={L}, H={H} con la firma actual {sig}.")
        b = select_best(df, cfg.gap_ratio_max)
        arch_map[H] = (parse_tuple(b["arquitectura"]), parse_tuple(b["dropout_mask"]))
        cols = ["arquitectura", "dropout_mask", "best_val_rmse", "gap_ratio", "holdout_rmse"]
        rows.append({"lag": L, "H": H, **b[cols].to_dict()})
    return arch_map, pd.DataFrame(rows)
