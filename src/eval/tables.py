"""
tables
======

Tablas obligatorias de la sección 6 a partir de ``*_fold_metrics.csv``
(todas sobre **validación**; el hold-out va aparte).
"""

import pandas as pd

__all__ = ["fold_table", "consolidated_table", "strategy_table"]

_COLS = ["MAPE", "MAE", "RMSE", "MSE", "BDS_pvalue_h1"]


def fold_table(fold_df: pd.DataFrame, strategy: str, L: int, H: int) -> pd.DataFrame:
    """Filas = Fold 1..K + Mean + Std para una (estrategia, lag, H)."""
    d = fold_df.query("estrategia == @strategy and lag == @L and H == @H").set_index("fold")[_COLS]
    d.index = [f"Fold {i}" for i in d.index]
    return pd.concat([d, d.mean().to_frame("Mean").T, d.std().to_frame("Std").T])


def consolidated_table(fold_df: pd.DataFrame, strategy: str, metric: str = "RMSE") -> pd.DataFrame:
    """Matriz lag × H con el promedio de validación de ``metric``."""
    d = fold_df[fold_df["estrategia"] == strategy]
    return d.groupby(["lag", "H"])[metric].mean().unstack("H")


def strategy_table(fold_df: pd.DataFrame) -> pd.DataFrame:
    """``estrategia, lag, horizonte H, RMSE, MAPE, MAE, MSE, BDS_pvalue_h1`` (promedios por fold)."""
    t = fold_df.groupby(["estrategia", "lag", "H"])[["RMSE", "MAPE", "MAE", "MSE", "BDS_pvalue_h1"]].mean()
    return t.reset_index().rename(columns={"H": "horizonte H"})
