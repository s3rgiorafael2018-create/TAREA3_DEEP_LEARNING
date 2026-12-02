"""
grid
====

Búsqueda exhaustiva de arquitectura MLP (sección 4, basada en ``architectures_dropout.ipynb``).

* Arquitecturas: ``itertools.product(neuronas, repeat=n)`` para n = 1..max_capas.
* Dropout: las 2^n máscaras booleanas por arquitectura, tasa fija 0.5 (D6).
* Por candidato: ``best_val_rmse``, ``last_train_rmse``, ``gap``, ``gap_ratio``,
  ``holdout_rmse`` (solo evidencia) y curvas por época.
* Selección: ``gap_ratio < 0.15`` y menor ``best_val_rmse``. **Nunca con el hold-out.**

Entrenamiento con early stopping (estilo brent): ver ``src.trainer.early_stopping``.
Los RMSE de la grilla están en la escala estandarizada del fold (la que reporta Keras);
``holdout_rmse_usd`` se agrega como referencia en dólares.
La grilla es **reanudable**: cada candidato se agrega al CSV al terminar y se salta si ya existe.
"""

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CFG, Config
from src.utils.io import append_row_csv, ensure_dir
from src.utils.logger import setup_logger
from src.utils.signature import run_signature

__all__ = [
    "architecture_space", "dropout_masks", "grid_size", "run_grid", "select_best", "top_k", "search_paths",
    "parse_tuple", "grid_signature",
]


def architecture_space(neuronas=CFG.neuronas, max_capas: int = CFG.max_capas) -> list[tuple[int, ...]]:
    """Todas las combinaciones con repetición de 1 a ``max_capas`` capas."""
    return [comb for n in range(1, max_capas + 1) for comb in itertools.product(neuronas, repeat=n)]


def dropout_masks(n_capas: int) -> list[tuple[bool, ...]]:
    """Las 2^n máscaras booleanas (bit i → Dropout tras la capa i)."""
    return [tuple(bool((m >> i) & 1) for i in range(n_capas)) for m in range(2**n_capas)]


def grid_size(neuronas=CFG.neuronas, max_capas: int = CFG.max_capas) -> int:
    """Número total de candidatos (584 con 4 neuronas y 3 capas)."""
    return sum(len(neuronas) ** n * 2**n for n in range(1, max_capas + 1))


def search_paths(L: int, H: int, results_dir: Path = CFG.results_dir) -> tuple[Path, Path]:
    """(CSV de resultados, JSON de curvas) para (lag, horizonte)."""
    base = Path(results_dir) / f"architecture_search_lag{L}_h{H}"
    return base.with_suffix(".csv"), Path(f"{base}_curves.json")


def _key(arch, mask) -> str:
    return f"{arch}|{mask}"


def grid_signature(cfg: Config) -> str:
    """Firma de la grilla: parámetros de entrenamiento + partición + bloque de búsqueda."""
    return run_signature(cfg, "main_strategy", "search_block", exclude=("refit_full",))


def _write_json_atomic(path: Path, obj) -> None:
    tmp = Path(f"{path}.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _read_done(csv_paths: list[Path], sig: str) -> tuple[pd.DataFrame, int]:
    """Filas ya entrenadas con la misma firma (y cuántas se ignoran por firma distinta)."""
    frames = [pd.read_csv(p) for p in csv_paths if p.exists()]
    if not frames:
        return pd.DataFrame(), 0
    df = pd.concat(frames, ignore_index=True)
    if "signature" not in df.columns:
        return df.iloc[0:0], len(df)
    same = df["signature"] == sig
    return df[same].drop_duplicates(["arquitectura", "dropout_mask"], keep="last"), int((~same).sum())


def _train_candidates(candidates, arrays: dict, L: int, H: int, cfg: Config, csv_path: Path, curves_path: Path,
                      sig: str, log_name: str, verbose: bool, tag: str = "") -> None:
    """Entrena una lista de candidatos y agrega cada fila al CSV (reanudable)."""
    from src.models.mlp_keras import rmse_inference, train_mlp

    log = setup_logger(log_name, cfg.results_dir.parent / "logs")
    curves = json.loads(curves_path.read_text()) if curves_path.exists() else {}
    sy = arrays["scaler_y"]
    for i, (arch, mask) in enumerate(candidates, 1):
        t0 = time.time()
        model, info = train_mlp(
            arch, mask, arrays["X_fit"], arrays["y_fit"], arrays["X_es"], arrays["y_es"],
            arrays["X_val"], arrays["y_val"],
            max_epochs=cfg.max_epochs, batch_size=cfg.batch_size, patience=cfg.patience,
            tolerance=cfg.tolerance, dropout_rate=cfg.dropout_rate, seed=cfg.seed,
            steps_per_execution=cfg.steps_per_execution,
        )
        be = max(info["best_epoch"], 1)
        best_val = float(np.min(info["val_curve"]))
        # C3: train RMSE en inferencia (Dropout apagado) con los pesos restaurados, comparable con val
        last_train = rmse_inference(model, arrays["X_fit"], arrays["y_fit"])
        gap = abs(last_train - best_val)
        pred_hold = np.asarray(model(arrays["X_hold"].astype("float32"), training=False))
        yh, ph = sy.inverse_transform(arrays["y_hold"]), sy.inverse_transform(pred_hold)
        if arrays.get("ref_hold") is not None:  # window_norm="returns": volver a USD con el último precio
            yh, ph = (yh + 1.0) * arrays["ref_hold"], (ph + 1.0) * arrays["ref_hold"]
        row = {
            "lag": L, "H": H, "arquitectura": str(arch), "dropout_mask": str(mask), "n_capas": len(arch),
            "n_dropout": int(sum(mask)), "best_val_rmse": best_val,
            "val_rmse_restored": info["val_curve"][be - 1], "last_train_rmse": last_train,
            "last_train_rmse_keras": info["train_curve"][be - 1],
            "gap": gap, "gap_ratio": gap / best_val,
            "best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"], "converged": info["converged"],
            "holdout_rmse": float(np.sqrt(np.mean((arrays["y_hold"] - pred_hold) ** 2))),
            "holdout_rmse_usd": float(np.mean(np.sqrt(np.mean((yh - ph) ** 2, axis=0)))),
            "train_time_sec": round(time.time() - t0, 2), "signature": sig,
        }
        append_row_csv(row, csv_path)
        curves[_key(arch, mask)] = {k: info[k] for k in ("train_curve", "train_curve_inference", "es_curve", "val_curve")}
        _write_json_atomic(curves_path, curves)
        log.info(f"{tag}{arch} {mask} val={best_val:.4f} gap_ratio={row['gap_ratio']:.3f} "
                 f"epochs={info['epochs_run']} conv={info['converged']} t={row['train_time_sec']}s")
        if not info["converged"]:
            log.warning(f"{arch} {mask}: llegó a max_epochs={cfg.max_epochs} sin disparar early stopping")
        if verbose and (i % 25 == 0 or i == len(candidates)):
            print(f"  {tag}{i}/{len(candidates)}  último: {arch} {mask} val={best_val:.4f} "
                  f"épocas={info['epochs_run']} ({row['train_time_sec']}s)", flush=True)


def _worker(job: dict) -> None:
    """Proceso hijo de la grilla paralela: configura TF (hilos, GPU compartida) y entrena su lote."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(job["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)  # varios procesos comparten la VRAM
    _train_candidates(job["candidates"], job["arrays"], job["L"], job["H"], job["cfg"], Path(job["csv"]),
                      Path(job["curves"]), job["sig"], job["log_name"], job["verbose"], tag=f"[w{job['w']}] ")


def run_grid(
    sf,
    n_steps_input: int,
    n_steps_forecast: int,
    cfg: Config = CFG,
    resume: bool = True,
    max_candidates: int | None = None,
    verbose: bool = True,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Entrena todos los candidatos para un (lag, H) sobre un fold ya escalado.

    Args:
        sf: ``ScaledFold`` (``scale_fold``) con partes ``fit``/``es`` (early stopping), ``val`` y ``hold``.
        max_candidates: limita la grilla (solo para pruebas rápidas).
        n_jobs: procesos en paralelo (por defecto ``cfg.n_jobs``). Cada candidato fija su semilla,
            así que el resultado no depende de en qué proceso se entrene.

    Cada candidato se entrena con early stopping (``cfg.max_epochs``, ``cfg.batch_size``,
    ``cfg.patience``, ``cfg.tolerance``) monitoreando el 20 % final del train; la validación
    del fold solo se registra (``val_curve``). La grilla **solo elige la arquitectura**: el modelo
    final se reentrena después con todo el tramo CV (``src.trainer.final``).

    Columnas por candidato:
        ``best_val_rmse`` = mín. de ``val_curve`` (definición del profesor);
        ``val_rmse_restored`` = RMSE de validación con los pesos restaurados;
        ``last_train_rmse`` = RMSE de train **en inferencia** (sin Dropout) con los pesos restaurados;
        ``last_train_rmse_keras`` = el que reporta Keras (con Dropout activo, solo informativo);
        ``gap = |last_train_rmse - best_val_rmse|`` y ``gap_ratio = gap / best_val_rmse``;
        ``signature`` = firma de parámetros (la reanudación solo reutiliza filas con la misma firma).

    Returns:
        DataFrame con una fila por candidato (sin curvas).
    """
    L, H = n_steps_input, n_steps_forecast
    n_jobs = n_jobs or cfg.n_jobs
    csv_path, curves_path = search_paths(L, H, cfg.results_dir)
    ensure_dir(csv_path.parent)
    sig = grid_signature(cfg)
    parts = sorted(csv_path.parent.glob(f"{csv_path.stem}.part*.csv"))
    _merge_parts(csv_path, curves_path)

    candidates = [(a, m) for a in architecture_space(cfg.neuronas, cfg.max_capas) for m in dropout_masks(len(a))]
    if max_candidates is not None:
        candidates = candidates[:max_candidates]
    done_df, n_other = _read_done([csv_path, *parts], sig) if resume else (pd.DataFrame(), 0)
    done = set() if done_df.empty else {_key(a, m) for a, m in zip(done_df["arquitectura"], done_df["dropout_mask"])}
    pending = [(a, m) for a, m in candidates if _key(a, m) not in done]
    if verbose:
        print(f"[grid lag={L} H={H} firma={sig}] {len(candidates)} candidatos, {len(pending)} pendientes"
              + (f" ({n_other} filas con otros parámetros se ignoran)" if n_other else ""))

    arrays = {k: getattr(sf, k) for k in ("X_fit", "y_fit", "X_es", "y_es", "X_val", "y_val", "X_hold", "y_hold")}
    arrays["scaler_y"] = sf.scaler_y
    arrays["ref_hold"] = sf.refs.get("hold") if sf.window_norm != "none" else None
    log_name = f"grid_lag{L}_h{H}"
    if n_jobs <= 1 or len(pending) <= 1:
        _train_candidates(pending, arrays, L, H, cfg, csv_path, curves_path, sig, log_name, verbose)
    else:
        import multiprocessing as mp

        n_jobs = min(n_jobs, len(pending))
        threads = max(1, (os.cpu_count() or n_jobs) // n_jobs)
        jobs = [{
            "w": w, "candidates": pending[w::n_jobs], "arrays": arrays, "L": L, "H": H, "cfg": cfg, "sig": sig,
            "csv": str(csv_path.with_suffix(f".part{w}.csv")), "curves": f"{curves_path}.part{w}",
            "log_name": f"{log_name}_w{w}", "verbose": verbose, "threads": threads,
        } for w in range(n_jobs)]
        with mp.get_context("spawn").Pool(n_jobs) as pool:
            pool.map(_worker, jobs)
        _merge_parts(csv_path, curves_path)

    wanted = {_key(*c) for c in candidates}
    df, _ = _read_done([csv_path], sig)
    if df.empty:
        return df
    df = df[[_key(a, m) in wanted for a, m in zip(df["arquitectura"], df["dropout_mask"])]]
    return df.reset_index(drop=True)


def _merge_parts(csv_path: Path, curves_path: Path) -> None:
    """Une los CSV/JSON parciales de los procesos en los archivos principales y borra los parciales."""
    parts = sorted(csv_path.parent.glob(f"{csv_path.stem}.part*.csv"))
    if not parts:
        return
    frames = ([pd.read_csv(csv_path)] if csv_path.exists() else []) + [pd.read_csv(p) for p in parts]
    pd.concat(frames, ignore_index=True).to_csv(csv_path, index=False)
    curves = json.loads(curves_path.read_text()) if curves_path.exists() else {}
    for cp in sorted(curves_path.parent.glob(f"{curves_path.name}.part*")):
        if cp.suffix == ".tmp":
            continue
        curves.update(json.loads(cp.read_text()))
        cp.unlink()
    _write_json_atomic(curves_path, curves)
    for p in parts:
        p.unlink()


def select_best(df: pd.DataFrame, gap_ratio_max: float = CFG.gap_ratio_max) -> pd.Series:
    """Candidatos balanceados (``gap_ratio < máx``) ordenados por ``best_val_rmse``; devuelve el mejor.

    Si ningún candidato cumple el filtro, se avisa y se elige el de menor ``best_val_rmse``
    (hay que documentarlo en el informe).
    """
    cand = top_k(df, k=None, gap_ratio_max=gap_ratio_max)
    if cand.empty:
        print(f"Aviso: ningún candidato con gap_ratio < {gap_ratio_max}; se usa el menor best_val_rmse.")
        cand = df.sort_values("best_val_rmse")
    return cand.iloc[0]


def top_k(df: pd.DataFrame, k: int | None = 5, gap_ratio_max: float = CFG.gap_ratio_max) -> pd.DataFrame:
    """Top-k candidatos balanceados ordenados por ``best_val_rmse`` (tabla Top-5 obligatoria)."""
    cand = df[df["gap_ratio"] < gap_ratio_max].sort_values("best_val_rmse")
    return cand if k is None else cand.head(k)


def parse_tuple(s: str) -> tuple:
    """``"(64, 32)"`` → ``(64, 32)``; ``"(True, False)"`` → ``(True, False)``."""
    import ast

    return tuple(ast.literal_eval(s))
