"""
plots
=====

Gráficas obligatorias de la sección 8. Todas devuelven la figura para que la libreta
la muestre y la guarde (``src.utils.io.save_fig`` → ``notebooks/figs/``).
Toda métrica de CV se rotula como **validación**.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.search.grid import top_k

__all__ = [
    "pick_folds", "plot_fold_predictions", "plot_rmse_by_fold", "plot_rmse_by_step",
    "plot_rmse_vs_horizon", "plot_strategy_rmse", "plot_partition_scheme", "plot_learning_curves",
]


def pick_folds(fold_df: pd.DataFrame, strategy: str, L: int, H: int) -> dict[str, int]:
    """Fold mejor, peor y mediano por RMSE de validación."""
    d = fold_df.query("estrategia == @strategy and lag == @L and H == @H").sort_values("RMSE")
    return {"mejor": int(d.iloc[0]["fold"]), "mediano": int(d.iloc[len(d) // 2]["fold"]), "peor": int(d.iloc[-1]["fold"])}


def plot_fold_predictions(values, dates, preds: dict, fold: int, step: int = 1, final: dict | None = None, title: str = ""):
    """Serie con timestamps: train/val (y hold-out si se pasa ``final``) actual vs predicho para el paso ``step``.

    ``preds`` = salida de ``load_predictions``; ``final`` = salida de ``train_final``.
    """
    values, dates = np.asarray(values), pd.to_datetime(np.asarray(dates))
    h = step - 1
    fig, ax = plt.subplots(figsize=(13, 4))
    for split, c in (("train", "C0"), ("val", "C1")):
        idx, p = preds[f"fold{fold}_{split}_yidx"][:, h], preds[f"fold{fold}_{split}_pred"][:, h]
        o = np.argsort(idx)
        ax.plot(dates[idx[o]], values[idx[o]], color=c, lw=.8, label=f"{split} actual")
        ax.plot(dates[idx[o]], p[o], color=c, lw=.8, ls="--", alpha=.8, label=f"{split} predicho")
    if final is not None:
        idx, p = final["holdout_yidx"][:, h], final["holdout_pred"][:, h]
        ax.plot(dates[idx], values[idx], color="C2", lw=.8, label="hold-out actual")
        ax.plot(dates[idx], p, color="C2", lw=.8, ls="--", label="hold-out predicho")
    ax.set(title=title or f"Fold {fold} · paso h={step}", xlabel="Fecha", ylabel="USD")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def plot_rmse_by_fold(fold_df: pd.DataFrame, strategy: str, L: int, H: int):
    """Barras de RMSE de validación por fold."""
    d = fold_df.query("estrategia == @strategy and lag == @L and H == @H")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(d["fold"].astype(str), d["RMSE"])
    ax.axhline(d["RMSE"].mean(), color="k", ls="--", lw=1, label=f"media {d['RMSE'].mean():,.0f}")
    ax.set(title=f"RMSE validación por fold · {strategy} L={L} H={H}", xlabel="Fold", ylabel="RMSE val (USD)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_rmse_by_step(step_df: pd.DataFrame, strategy: str, L: int, H: int):
    """RMSE promedio (sobre folds) por paso h = 1..H."""
    d = step_df.query("estrategia == @strategy and lag == @L and H == @H").groupby("h")["RMSE"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.errorbar(d.index, d["mean"], yerr=d["std"], marker="o", ms=3, capsize=2)
    ax.set(title=f"RMSE validación por paso · {strategy} L={L} H={H}", xlabel="Paso h", ylabel="RMSE val (USD)")
    fig.tight_layout()
    return fig


def plot_rmse_vs_horizon(fold_df: pd.DataFrame, strategies=None):
    """RMSE promedio de validación vs H, una curva por lag y un panel por estrategia."""
    strategies = strategies or list(fold_df["estrategia"].unique())
    fig, axes = plt.subplots(1, len(strategies), figsize=(5.5 * len(strategies), 3.8), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], strategies):
        t = fold_df[fold_df["estrategia"] == s].groupby(["lag", "H"])["RMSE"].mean().unstack("H")
        for L, row in t.iterrows():
            ax.plot(row.index, row.values, marker="o", label=f"{L} lags")
        ax.set(title=s, xlabel="Horizonte H (días)", ylabel="RMSE val promedio (USD)")
        ax.legend()
    fig.tight_layout()
    return fig


def plot_strategy_rmse(fold_df: pd.DataFrame, L: int, H: int):
    """RMSE de validación por fold, una línea por estrategia."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for s, d in fold_df.query("lag == @L and H == @H").groupby("estrategia"):
        ax.plot(d["fold"], d["RMSE"], marker="o", label=s)
    ax.set(title=f"RMSE validación por fold y estrategia · L={L} H={H}", xlabel="Fold", ylabel="RMSE val (USD)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_partition_scheme(folds_by_strategy: dict, n_cv: int, n_hold: int, dates=None):
    """Esquema de qué tramo es train / validación en cada fold, más el hold-out reservado.

    ``folds_by_strategy`` = ``{estrategia: get_folds(...)}``. Se marca el día del primer target de cada ventana.
    """
    n_s = len(folds_by_strategy)
    fig, axes = plt.subplots(n_s, 1, figsize=(13, 1.2 + 0.45 * sum(len(f) for f in folds_by_strategy.values())), squeeze=False)
    x = pd.to_datetime(np.asarray(dates)) if dates is not None else np.arange(n_cv + n_hold)
    for ax, (s, folds) in zip(axes[:, 0], folds_by_strategy.items()):
        for f in folds:
            y = len(folds) - f.k
            ax.scatter(x[f.y_tr[:, 0]], np.full(len(f.y_tr), y), s=1, color="C0", marker="|")
            ax.scatter(x[f.y_val[:, 0]], np.full(len(f.y_val), y), s=1, color="C1", marker="|")
        ax.axvspan(x[n_cv], x[n_cv + n_hold - 1], color="C2", alpha=.3)
        ax.set_yticks(range(1, len(folds) + 1), [f"Fold {len(folds) - i + 1}" for i in range(1, len(folds) + 1)])
        ax.set_title(f"{s} (azul = train, naranja = validación, verde = hold-out)")
    fig.tight_layout()
    return fig


def plot_learning_curves(search_df: pd.DataFrame, curves_path, k: int = 3, title: str = ""):
    """Train RMSE vs Val RMSE por época del Top-k balanceado."""
    curves = json.loads(open(curves_path).read())
    top = top_k(search_df, k)
    fig, axes = plt.subplots(1, max(len(top), 1), figsize=(5 * max(len(top), 1), 3.5), squeeze=False)
    for ax, (_, r) in zip(axes[0], top.iterrows()):
        c = curves[f"{r['arquitectura']}|{r['dropout_mask']}"]
        ax.plot(range(1, len(c["train_curve"]) + 1), c["train_curve"], label="Train RMSE")
        ax.plot(range(1, len(c["val_curve"]) + 1), c["val_curve"], label="Val RMSE")
        if c.get("es_curve"):
            ax.plot(range(1, len(c["es_curve"]) + 1), c["es_curve"], ls=":", label="Early-stop RMSE")
        ax.axvline(int(r["best_epoch"]), color="k", ls="--", lw=.8)
        ax.set(title=f"{r['arquitectura']} {r['dropout_mask']}", xlabel="Época", ylabel="RMSE (escalado)")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    return fig
