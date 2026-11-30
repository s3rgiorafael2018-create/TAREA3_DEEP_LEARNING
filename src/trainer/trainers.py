"""
trainers
========

Interfaz de alto nivel con el mismo estilo que ``WalkForwardTrainer`` de brent:
una función que define el espacio de búsqueda, un ``output_dir`` por ejecución y ``.run()``.

Diferencia clave con brent: el profesor exige **búsqueda exhaustiva por grilla**
(sección 4), no Optuna. Por eso el espacio no se *muestrea* con ``trial.suggest_*``:
se declaran las listas y se recorren **todas** las combinaciones.

Ejemplo::

    def mlp_search_space() -> dict:
        return {
            "neuronas": [32, 64, 128, 256],   # obligatorio
            "max_capas": 3,                    # obligatorio (mínimo 3)
            "dropout_rate": 0.5,               # D6
            "max_epochs": 300, "batch_size": 32,
            "patience": 20, "tolerance": 1e-5, "es_val_frac": 0.2,
            "seed": 42,
        }

    exec_id = 1
    exec_dir = RESULTS_PATH / f"exec_{exec_id}"

    trainer = GridSearchTrainer(
        lag=14, horizon=14,
        strategy="forwardChaining", n_blocks=5, warmup_frac=0.5, search_block=-1,
        output_dir=exec_dir,
        search_space_fn=mlp_search_space,
        gap_ratio_max=0.15,
        n_jobs=12,                             # procesos en paralelo (núcleos físicos)
    )
    results = trainer.run(values, n_cv)       # reanudable: si se corta, vuelve a llamar .run()
    trainer.top_k(5); trainer.best_            # Top-5 y ganador (nunca elegido con el hold-out)

    cv = CrossValTrainer(arch_map={14: trainer.best_arch_}, output_dir=exec_dir,
                         lags=(7, 14, 21, 28), horizons=(14,), search_space_fn=mlp_search_space)
    fold_metrics, step_metrics = cv.run(values, n_cv)   # 3 estrategias × lags × H
"""

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG, Config
from src.search.grid import grid_size, parse_tuple, select_best, top_k

__all__ = ["GridSearchTrainer", "CrossValTrainer", "default_search_space"]

_SPACE_KEYS = {
    "neuronas", "max_capas", "dropout_rate", "max_epochs", "batch_size", "patience",
    "tolerance", "es_val_frac", "seed", "steps_per_execution",
}


def default_search_space() -> dict:
    """Espacio y parámetros por defecto (= especificación)."""
    return {
        "neuronas": list(CFG.neuronas), "max_capas": CFG.max_capas, "dropout_rate": CFG.dropout_rate,
        "max_epochs": CFG.max_epochs, "batch_size": CFG.batch_size, "patience": CFG.patience,
        "tolerance": CFG.tolerance, "es_val_frac": CFG.es_val_frac, "seed": CFG.seed,
    }


def _make_cfg(output_dir, search_space_fn, **extra) -> Config:
    space = (search_space_fn or default_search_space)()
    unknown = set(space) - _SPACE_KEYS
    if unknown:
        raise ValueError(f"Claves no soportadas en el espacio: {sorted(unknown)}. Válidas: {sorted(_SPACE_KEYS)}")
    if "neuronas" in space:
        space["neuronas"] = tuple(space["neuronas"])
    if space.get("max_capas", CFG.max_capas) < 3:
        raise ValueError("El profesor exige max_capas >= 3.")
    return dataclasses.replace(CFG, results_dir=Path(output_dir), **space, **extra)


class GridSearchTrainer:
    """Búsqueda exhaustiva de arquitectura para un (lag, horizonte)."""

    def __init__(
        self,
        lag: int,
        horizon: int,
        output_dir: str | Path,
        search_space_fn: Callable[[], dict] | None = None,
        strategy: str = "forwardChaining",
        n_blocks: int = 5,
        warmup_frac: float = 0.5,
        search_block: int = -1,
        gap_ratio_max: float = 0.15,
        max_candidates: int | None = None,
        n_jobs: int = 1,
    ) -> None:
        self.lag, self.horizon = lag, horizon
        self.cfg = _make_cfg(
            output_dir, search_space_fn, main_strategy=strategy, n_blocks=n_blocks,
            fc_warmup_frac=warmup_frac, search_block=search_block, gap_ratio_max=gap_ratio_max, n_jobs=n_jobs,
        )
        self.max_candidates = max_candidates
        self.results_: pd.DataFrame | None = None
        self.cfg.results_dir.mkdir(parents=True, exist_ok=True)
        (self.cfg.results_dir / f"search_config_lag{lag}_h{horizon}.json").write_text(
            json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(self.cfg).items()
                        if not isinstance(v, Path)}, indent=2)
        )

    @property
    def n_candidates(self) -> int:
        """Tamaño de la grilla (584 con el espacio obligatorio)."""
        return grid_size(self.cfg.neuronas, self.cfg.max_capas)

    def run(self, values: np.ndarray, n_cv: int, verbose: bool = True) -> pd.DataFrame:
        """Ejecuta (o reanuda) la grilla y guarda ``architecture_search_lag{L}_h{H}.csv`` + curvas."""
        from src.search.runner import search_config

        self.results_ = search_config(
            values, n_cv, self.lag, self.horizon, self.cfg, max_candidates=self.max_candidates, verbose=verbose
        )
        return self.results_

    def top_k(self, k: int = 5) -> pd.DataFrame:
        """Top-k balanceados (``gap_ratio < máx``) por ``best_val_rmse``."""
        return top_k(self._res(), k, self.cfg.gap_ratio_max)

    @property
    def best_(self) -> pd.Series:
        """Fila del candidato ganador."""
        return select_best(self._res(), self.cfg.gap_ratio_max)

    @property
    def best_arch_(self) -> tuple[tuple[int, ...], tuple[bool, ...]]:
        """``(arquitectura, dropout_mask)`` del ganador, listo para ``CrossValTrainer``/``train_final``."""
        b = self.best_
        return parse_tuple(b["arquitectura"]), parse_tuple(b["dropout_mask"])

    def _res(self) -> pd.DataFrame:
        if self.results_ is None:
            raise RuntimeError("Primero llama a .run().")
        return self.results_


class CrossValTrainer:
    """Evalúa el MLP ganador (o el baseline) fold a fold en estrategias × lags × horizontes."""

    def __init__(
        self,
        output_dir: str | Path,
        arch_map: dict | None = None,
        strategies=CFG.strategies,
        lags=CFG.lags,
        horizons=CFG.horizons,
        model_kind: str = "keras",
        search_space_fn: Callable[[], dict] | None = None,
        n_blocks: int = 5,
        warmup_frac: float = 0.5,
    ) -> None:
        self.arch_map, self.model_kind = arch_map, model_kind
        self.strategies, self.lags, self.horizons = tuple(strategies), tuple(lags), tuple(horizons)
        self.cfg = _make_cfg(output_dir, search_space_fn, n_blocks=n_blocks, fc_warmup_frac=warmup_frac)

    def run(self, values: np.ndarray, n_cv: int, tag: str = "cv") -> tuple[pd.DataFrame, pd.DataFrame]:
        """Guarda ``{tag}_{modelo}_fold_metrics.csv``, ``..._step_metrics.csv`` y predicciones (reanudable)."""
        from src.trainer.cv_trainer import run_matrix

        return run_matrix(
            values, n_cv, self.arch_map, self.strategies, self.lags, self.horizons, self.model_kind, self.cfg, tag=tag
        )
