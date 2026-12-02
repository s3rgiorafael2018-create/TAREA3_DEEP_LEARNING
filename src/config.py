"""
config
======

Única fuente de verdad de los parámetros del experimento (ver docs/ESPECIFICACION.md).
Los notebooks y scripts importan ``CFG`` y pueden sobrescribir campos con
``dataclasses.replace(CFG, ...)``.
"""

from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Config", "CFG", "ROOT"]

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    """Parámetros del pipeline. Valores por defecto = decisiones tomadas en la especificación."""

    # Matriz de experimentos (obligatorio)
    lags: tuple[int, ...] = (7, 14, 21, 28)
    horizons: tuple[int, ...] = (7, 14, 21, 28)
    strategies: tuple[str, ...] = ("forwardChaining", "groupKFold", "kFold")
    main_strategy: str = "forwardChaining"

    # Hold-out (D4) y particiones
    holdout_frac: float = 0.10
    n_steps_jump: int = 1
    n_blocks: int = 5            # bloques en FC y KF (GK trae 5 nativos)
    fc_warmup_frac: float = 0.5  # fracción de folds FC que solo entrena (como `warmup` en brent)

    # Búsqueda de arquitectura (sección 4)
    neuronas: tuple[int, ...] = (32, 64, 128, 256)
    max_capas: int = 3
    dropout_rate: float = 0.5    # D6
    gap_ratio_max: float = 0.15
    search_block: int = -1       # bloque FC usado en la búsqueda (-1 = el más reciente)
    n_jobs: int = 1              # procesos en paralelo para la grilla (CPU o una GPU compartida)

    # Entrenamiento con early stopping (mismo esquema que brent: split cronológico interno 80/20,
    # paciencia, tolerancia y restauración de los mejores pesos)
    max_epochs: int = 300
    batch_size: int = 32
    patience: int = 20
    tolerance: float = 1e-5      # mejora mínima de la pérdida de monitoreo para resetear la paciencia
    es_val_frac: float = 0.2     # fracción final (cronológica) del train usada para monitorear
    # "returns": cada ventana se expresa relativa a su último precio observado (x / x_t - 1, y / x_t - 1)
    # antes del StandardScaler; al desescalar se multiplica por x_t. "none": niveles en USD.
    window_norm: str = "returns"
    refit_full: bool = True      # tras el ES, reentrenar con TODO el train durante best_epoch épocas (CV y final)
    # 1 = seguro en todas las versiones. Con Keras 3.5 (TF 2.17), >1 deja los logs vacíos, no acelera
    # y cambia levemente el resultado; con Keras >= 3.10 acelera ~35 %.
    steps_per_execution: int = 1
    seed: int = 42

    # Baseline sklearn
    baseline_hidden: tuple[int, ...] = (64, 32)
    baseline_max_iter: int = 300

    # Rutas
    results_dir: Path = field(default=ROOT / "results")
    figs_dir: Path = field(default=ROOT / "notebooks" / "figs")
    app_dir: Path = field(default=ROOT / "app")


CFG = Config()
