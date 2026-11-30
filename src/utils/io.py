"""
io
==

Guardado de tablas, figuras y artefactos con nombres estables.
"""

from pathlib import Path

import pandas as pd

__all__ = ["ensure_dir", "save_csv", "save_fig", "append_row_csv"]


def ensure_dir(path: str | Path) -> Path:
    """Crea el directorio si no existe y lo devuelve como ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_csv(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Guarda ``df`` en CSV creando la carpeta padre."""
    p = Path(path)
    ensure_dir(p.parent)
    df.to_csv(p, index=index)
    return p


def append_row_csv(row: dict, path: str | Path) -> None:
    """Agrega una fila a un CSV (lo crea con cabecera si no existe). Permite reanudar la grilla."""
    p = Path(path)
    ensure_dir(p.parent)
    pd.DataFrame([row]).to_csv(p, mode="a", header=not p.exists(), index=False)


def save_fig(fig, path: str | Path, dpi: int = 150) -> Path:
    """Guarda una figura de matplotlib en PNG."""
    p = Path(path)
    ensure_dir(p.parent)
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    return p
