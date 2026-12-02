"""
final
=====

Modelo final por horizonte (secciones 3 y 9): mejor arquitectura + estrategia final,
**reentrenado con toda la serie previa al hold-out** y evaluado una sola vez en el hold-out.

Patrón en dos fases (C2 de la revisión): (1) early stopping con el 20 % final del tramo CV solo
para obtener ``best_epoch``; (2) scalers y modelo nuevos ajustados con **todas** las ventanas
del tramo CV durante ``best_epoch`` épocas. La grilla solo eligió la arquitectura.
Guarda los artefactos que consume la API: ``app/model_h{H}.keras`` y ``app/scalers_h{H}.joblib``.
"""

import json

import joblib
import numpy as np
import pandas as pd

from src.config import CFG, Config
from src.data.windows import holdout_windows_idx, make_windows_idx
from src.eval.metrics import per_step_metrics
from src.eval.residuals import bds_pvalue_h1
from src.trainer.scaling import scale_fold
from src.utils.io import ensure_dir

__all__ = ["train_final", "final_table"]


def train_final(
    values: np.ndarray,
    n_cv: int,
    L: int,
    H: int,
    arch: tuple[int, ...],
    mask: tuple[bool, ...],
    cfg: Config = CFG,
    save: bool = True,
) -> dict:
    """Entrena con todas las ventanas del tramo CV y evalúa en el hold-out.

    Returns:
        dict con ``metrics`` (resumen hold-out + BDS h1), ``step_metrics`` (por h),
        ``history`` y las predicciones/índices de train y hold-out para las gráficas.
    """
    from src.models.mlp_keras import train_mlp, train_mlp_fixed_epochs

    X_idx, y_idx = make_windows_idx(n_cv, L, H, cfg.n_steps_jump)
    Xh, yh = holdout_windows_idx(n_cv, len(values) - n_cv, L, H)
    # Fase 1: early stopping con el 20 % final del tramo CV → solo decide best_epoch.
    sf = scale_fold(values, X_idx, y_idx, X_hold_idx=Xh, y_hold_idx=yh, es_frac=cfg.es_val_frac,
                    window_norm=cfg.window_norm)
    model, info = train_mlp(
        arch, mask, sf.X_fit, sf.y_fit, sf.X_es, sf.y_es,
        max_epochs=cfg.max_epochs, batch_size=cfg.batch_size, patience=cfg.patience,
        tolerance=cfg.tolerance, dropout_rate=cfg.dropout_rate, seed=cfg.seed,
        steps_per_execution=cfg.steps_per_execution,
    )
    # Fase 2: scalers y modelo nuevos con TODA la serie previa al hold-out, best_epoch épocas.
    # El hold-out no interviene en ninguna de las dos fases.
    if cfg.refit_full:
        sf = scale_fold(values, X_idx, y_idx, X_hold_idx=Xh, y_hold_idx=yh, es_frac=None,
                        window_norm=cfg.window_norm)
        model, refit = train_mlp_fixed_epochs(
            arch, mask, sf.X_tr, sf.y_tr, info["best_epoch"], batch_size=cfg.batch_size,
            dropout_rate=cfg.dropout_rate, seed=cfg.seed, steps_per_execution=cfg.steps_per_execution,
        )
        info.update(refit)

    p_tr = sf.inverse_y(model.predict(sf.X_tr, verbose=0), "tr")
    p_ho = sf.inverse_y(model.predict(sf.X_hold, verbose=0), "hold")
    y_ho = sf.inverse_y(sf.y_hold, "hold")
    st = per_step_metrics(y_ho, p_ho)
    metrics = {
        "lag": L, "H": H, "arquitectura": str(arch), "dropout_mask": str(mask), "n_train": len(X_idx), "n_holdout": len(Xh),
        **{m: float(st[m].mean()) for m in ("MAPE", "MAE", "RMSE", "MSE")},
        "BDS_pvalue_h1": bds_pvalue_h1(y_ho, p_ho),
        "best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"], "converged": info["converged"],
        "refit_full": cfg.refit_full, "refit_epochs": info.get("refit_epochs"), "window_norm": cfg.window_norm,
        "n_fit": len(sf.X_fit),  # ventanas con las que se ajustaron scalers y pesos finales
    }
    if save:
        app = ensure_dir(cfg.app_dir)
        model.save(app / f"model_h{H}.keras")
        joblib.dump({"x": sf.scaler_x, "y": sf.scaler_y}, app / f"scalers_h{H}.joblib")
        (app / f"meta_h{H}.json").write_text(json.dumps(metrics, indent=2))
        out = ensure_dir(cfg.results_dir / "predictions")
        np.savez_compressed(
            out / f"final_lag{L}_h{H}.npz", train_yidx=y_idx, train_pred=p_tr, holdout_yidx=yh, holdout_pred=p_ho
        )
        (out / f"final_lag{L}_h{H}.history.json").write_text(json.dumps(info))
    return {
        "metrics": metrics,
        "step_metrics": st.reset_index().assign(lag=L, H=H),
        "history": info,
        "train_yidx": y_idx, "train_pred": p_tr, "holdout_yidx": yh, "holdout_pred": p_ho,
    }


def final_table(results: list[dict]) -> pd.DataFrame:
    """Une las métricas de hold-out de varios horizontes en una tabla."""
    return pd.DataFrame([r["metrics"] for r in results])
