"""
cv_trainer
==========

Entrenamiento fold a fold (sección 5) para cada estrategia × lag × horizonte.

Contrato con la libreta: el trainer **recibe** la serie ya preparada en la libreta
(``values`` = cierre en USD de CV + hold-out concatenados, ``dates`` y ``n_cv``) y se
encarga solo de lo que debe ocurrir dentro de cada fold para evitar fugas:
ventanas (vía tsxv), escalado con fit en train, entrenamiento (early stopping → reentreno con
todo el train del fold durante ``best_epoch`` épocas si ``cfg.refit_full``), predicción con un
único forward pass y métricas en USD. El hold-out no se toca aquí.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG, Config
from src.cv.splits import get_folds
from src.eval.metrics import per_step_metrics
from src.eval.residuals import bds_pvalue_h1
from src.trainer.scaling import scale_fold
from src.utils.io import ensure_dir, save_csv
from src.utils.signature import run_signature

__all__ = [
    "ConfigResult", "evaluate_config", "run_matrix", "screen_lags_baseline", "load_predictions", "cv_signature",
]


@dataclass
class ConfigResult:
    """Resultados de una (estrategia, lag, H)."""

    fold_metrics: pd.DataFrame
    step_metrics: pd.DataFrame
    predictions: dict[str, np.ndarray] = field(default_factory=dict)
    histories: dict[int, dict] = field(default_factory=dict)


def _keras_two_phase(values, f, L, H, arch, mask, cfg, seed):
    """Fase 1: early stopping (80/20 del train) → ``best_epoch``. Fase 2 (si ``cfg.refit_full``):
    scalers y modelo nuevos con **todo** el train del fold durante ``best_epoch`` épocas.

    Returns:
        (ScaledFold usado para predecir, pred_train, pred_val, info) en escala estandarizada.
    """
    from src.models.mlp_keras import train_mlp, train_mlp_fixed_epochs

    sf = scale_fold(values, f.X_tr, f.y_tr, f.X_val, f.y_val, es_frac=cfg.es_val_frac, window_norm=cfg.window_norm)
    model, info = train_mlp(
        arch, mask, sf.X_fit, sf.y_fit, sf.X_es, sf.y_es, sf.X_val, sf.y_val,
        max_epochs=cfg.max_epochs, batch_size=cfg.batch_size, patience=cfg.patience,
        tolerance=cfg.tolerance, dropout_rate=cfg.dropout_rate, seed=seed,
        steps_per_execution=cfg.steps_per_execution,
    )
    info["n_es"] = sf.n_es
    if cfg.refit_full:
        sf = scale_fold(values, f.X_tr, f.y_tr, f.X_val, f.y_val, es_frac=None, window_norm=cfg.window_norm)
        model, refit = train_mlp_fixed_epochs(
            arch, mask, sf.X_tr, sf.y_tr, info["best_epoch"], batch_size=cfg.batch_size,
            dropout_rate=cfg.dropout_rate, seed=seed, steps_per_execution=cfg.steps_per_execution,
        )
        info.update(refit)
    p_tr = model.predict(sf.X_tr, verbose=0)
    p_val = model.predict(sf.X_val, verbose=0)  # un único forward pass sobre todas las ventanas
    return sf, p_tr, p_val, info


def _baseline(values, f, H, cfg, seed):
    """MLPRegressor del borrador, sin early stopping (el de sklearn baraja su validación interna,
    lo que rompería el orden temporal), entrenado con el train completo del fold."""
    from src.models.baseline import build_baseline

    sf = scale_fold(values, f.X_tr, f.y_tr, f.X_val, f.y_val, es_frac=None, window_norm=cfg.window_norm)
    m = build_baseline(cfg.baseline_hidden, cfg.baseline_max_iter, random_state=seed).fit(sf.X_tr, sf.y_tr)
    return sf, m.predict(sf.X_tr).reshape(-1, H), m.predict(sf.X_val).reshape(-1, H), {}


def evaluate_config(
    values: np.ndarray,
    n_cv: int,
    strategy: str,
    L: int,
    H: int,
    arch: tuple[int, ...] | None = None,
    mask: tuple[bool, ...] | None = None,
    model_kind: str = "keras",
    cfg: Config = CFG,
) -> ConfigResult:
    """Entrena y evalúa (en validación) todos los folds de una configuración.

    Returns:
        ``ConfigResult`` con métricas por fold (resumen + BDS h1), por paso h y predicciones
        (índices de target + predicción en USD) de train y validación de cada fold.
    """
    if model_kind == "keras" and (arch is None or mask is None):
        raise ValueError("Para el MLP de Keras hay que pasar arch y mask (salen de la búsqueda).")
    folds = get_folds(strategy, n_cv, L, H, cfg.n_steps_jump, cfg.n_blocks, cfg.fc_warmup_frac)
    sig = cv_signature(cfg, model_kind, arch, mask)
    rows, steps, preds, hists = [], [], {}, {}
    for f in folds:
        t0 = time.time()
        if model_kind == "keras":
            sf, p_tr, p_val, hist = _keras_two_phase(values, f, L, H, arch, mask, cfg, cfg.seed + f.k)
        elif model_kind == "baseline":
            sf, p_tr, p_val, hist = _baseline(values, f, H, cfg, f.k)
        else:
            raise ValueError(f"model_kind desconocido: {model_kind}")
        y_tr_usd, y_val_usd = sf.inverse_y(sf.y_tr, "tr"), sf.inverse_y(sf.y_val, "val")
        p_tr_usd, p_val_usd = sf.inverse_y(p_tr, "tr"), sf.inverse_y(p_val, "val")

        st = per_step_metrics(y_val_usd, p_val_usd)
        st_tr = per_step_metrics(y_tr_usd, p_tr_usd)
        rows.append({
            "estrategia": strategy, "lag": L, "H": H, "modelo": model_kind, "fold": f.k + 1,
            "n_train": len(f.X_tr), "n_val": len(f.X_val), "n_purged": f.n_purged, "leakage_val_en_train": f.leakage,
            "val_start_idx": int(f.y_val[:, 0].min()), "val_end_idx": int(f.y_val[:, 0].max()),
            **{m: float(st[m].mean()) for m in ("MAPE", "MAE", "RMSE", "MSE")},
            "RMSE_train": float(st_tr["RMSE"].mean()),
            "n_es": hist.get("n_es"), "best_epoch": hist.get("best_epoch"), "epochs_run": hist.get("epochs_run"),
            "converged": hist.get("converged"), "refit_epochs": hist.get("refit_epochs"),
            "BDS_pvalue_h1": bds_pvalue_h1(y_val_usd, p_val_usd),
            "train_time_sec": round(time.time() - t0, 2), "signature": sig,
        })
        steps.append(st.reset_index().assign(estrategia=strategy, lag=L, H=H, modelo=model_kind, fold=f.k + 1))
        preds.update({
            f"fold{f.k + 1}_train_yidx": f.y_tr, f"fold{f.k + 1}_train_pred": p_tr_usd,
            f"fold{f.k + 1}_val_yidx": f.y_val, f"fold{f.k + 1}_val_pred": p_val_usd,
        })
        hists[f.k + 1] = hist
    return ConfigResult(pd.DataFrame(rows), pd.concat(steps, ignore_index=True), preds, hists)


def cv_signature(cfg: Config, model_kind: str, arch=None, mask=None) -> str:
    """Firma de una evaluación CV: parámetros + modelo (+ arquitectura si es Keras)."""
    if model_kind == "baseline":
        return run_signature(cfg, "baseline_hidden", "baseline_max_iter", model_kind=model_kind)
    return run_signature(cfg, model_kind=model_kind, arch=str(arch), mask=str(mask))


def _pred_path(cfg: Config, model_kind: str, strategy: str, L: int, H: int) -> Path:
    return cfg.results_dir / "predictions" / f"{model_kind}_{strategy}_lag{L}_h{H}.npz"


def load_predictions(strategy: str, L: int, H: int, model_kind: str = "keras", cfg: Config = CFG) -> dict[str, np.ndarray]:
    """Carga las predicciones guardadas por ``run_matrix``."""
    with np.load(_pred_path(cfg, model_kind, strategy, L, H)) as z:
        return {k: z[k] for k in z.files}


def run_matrix(
    values: np.ndarray,
    n_cv: int,
    arch_map: dict[int, tuple[tuple[int, ...], tuple[bool, ...]]] | None = None,
    strategies=None,
    lags=None,
    horizons=None,
    model_kind: str = "keras",
    cfg: Config = CFG,
    resume: bool = True,
    tag: str = "cv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recorre estrategia × lag × H, guarda CSV y predicciones. Reanudable.

    Args:
        arch_map: ``{H: (arquitectura, dropout_mask)}`` (o con clave ``(L, H)``) de la búsqueda.

    Salidas: ``results/{tag}_{model}_fold_metrics.csv``, ``results/{tag}_{model}_step_metrics.csv``
    y ``results/predictions/*.npz``.
    """
    strategies = strategies or cfg.strategies
    lags, horizons = lags or cfg.lags, horizons or cfg.horizons
    f_csv = cfg.results_dir / f"{tag}_{model_kind}_fold_metrics.csv"
    s_csv = cfg.results_dir / f"{tag}_{model_kind}_step_metrics.csv"
    if model_kind == "keras" and not arch_map:
        raise ValueError("Para model_kind='keras' hay que pasar arch_map={H: (arquitectura, dropout_mask)}.")
    fold_df = pd.read_csv(f_csv) if resume and f_csv.exists() else pd.DataFrame()
    step_df = pd.read_csv(s_csv) if resume and s_csv.exists() else pd.DataFrame()
    if not fold_df.empty and "signature" not in fold_df.columns:
        fold_df["signature"] = ""

    for s in strategies:
        for L in lags:
            for H in horizons:
                arch = mask = None
                if model_kind == "keras":
                    am = arch_map.get((L, H), arch_map.get(H))
                    if am is None:
                        raise KeyError(f"arch_map no tiene arquitectura para H={H} (ni para (L={L}, H={H})).")
                    arch, mask = am
                sig = cv_signature(cfg, model_kind, arch, mask)
                if not fold_df.empty:
                    prev = fold_df.query("estrategia == @s and lag == @L and H == @H")
                    if (prev["signature"] == sig).any():
                        continue
                    if len(prev):  # resultados viejos con otros parámetros: se reemplazan
                        print(f"  reemplazando {s} L={L} H={H}: firma distinta ({prev['signature'].iloc[0]} → {sig})")
                        keep = ~((fold_df["estrategia"] == s) & (fold_df["lag"] == L) & (fold_df["H"] == H))
                        fold_df = fold_df[keep]
                        if not step_df.empty:
                            step_df = step_df[~((step_df["estrategia"] == s) & (step_df["lag"] == L) & (step_df["H"] == H))]
                t0 = time.time()
                res = evaluate_config(values, n_cv, s, L, H, arch, mask, model_kind, cfg)
                fold_df = pd.concat([fold_df, res.fold_metrics], ignore_index=True)
                step_df = pd.concat([step_df, res.step_metrics], ignore_index=True)
                save_csv(fold_df, f_csv)
                save_csv(step_df, s_csv)
                ensure_dir(_pred_path(cfg, model_kind, s, L, H).parent)
                np.savez_compressed(_pred_path(cfg, model_kind, s, L, H), **res.predictions)
                if res.histories and any(res.histories.values()):
                    _pred_path(cfg, model_kind, s, L, H).with_suffix(".history.json").write_text(json.dumps(res.histories))
                print(f"[{model_kind}] {s:16s} L={L:2d} H={H:2d}  RMSE val={res.fold_metrics['RMSE'].mean():,.0f} "
                      f"BDS p={res.fold_metrics['BDS_pvalue_h1'].mean():.3f}  ({time.time() - t0:.0f}s)")
    return fold_df, step_df


def screen_lags_baseline(values: np.ndarray, n_cv: int, cfg: Config = CFG) -> tuple[pd.DataFrame, dict[int, int]]:
    """D3: barrido rápido 16 configs con el baseline en la estrategia principal → mejor lag por H."""
    fold_df, _ = run_matrix(values, n_cv, strategies=(cfg.main_strategy,), model_kind="baseline", cfg=cfg, tag="screen")
    tab = fold_df.groupby(["lag", "H"])["RMSE"].mean().unstack("H")
    best = {int(H): int(tab[H].idxmin()) for H in tab.columns}
    return tab, best
