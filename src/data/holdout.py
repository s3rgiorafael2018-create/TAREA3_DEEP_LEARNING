"""Hold-out temporal final (sección 3 de la especificación).

El hold-out se reserva ANTES de cualquier validación cruzada y no participa en la CV,
en la búsqueda de arquitectura ni en el ajuste de scalers.
"""
import pandas as pd

__all__ = ["split_holdout"]


def split_holdout(
    df: pd.DataFrame, holdout_frac: float = 0.10, horizons: tuple[int, ...] = (7, 14, 21, 28)
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (serie_cv, serie_holdout) con n_hold = max(int(N * frac), 2 * max(H)).

    Misma regla que el borrador del profesor:
        n_hold = max(int(len(y_full) * holdout_frac), 2 * max(horizons_list))
    """
    n_hold = max(int(len(df) * holdout_frac), 2 * max(horizons))
    if n_hold >= len(df):
        raise ValueError("El hold-out no puede cubrir toda la serie.")
    return df.iloc[:-n_hold].copy(), df.iloc[-n_hold:].copy()
