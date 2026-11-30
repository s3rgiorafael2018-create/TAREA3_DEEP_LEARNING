"""Pipeline completo por etapas (para correr fuera de la libreta, p. ej. de noche).

Uso, desde la raíz TAREA3_DEEP_LEARNING:
    python -m scripts.run_pipeline screen          # D3: baseline 16 configs → mejor lag por H
    python -m scripts.run_pipeline search          # grilla 584 en (lag*, H) — la etapa larga, reanudable
    python -m scripts.run_pipeline search --H 7    # solo un horizonte (para paralelizar en varias terminales)
    python -m scripts.run_pipeline cv              # MLP ganador × 16 configs × 3 estrategias
    python -m scripts.run_pipeline final           # reentrena por H y evalúa en hold-out → app/
Parámetros de entrenamiento (early stopping): --max-epochs 300 --batch-size 32 --patience 20 --tolerance 1e-5 --es-frac 0.2
Prueba rápida: --max-epochs 2 --max-candidates 4
"""

import argparse
import dataclasses
import json

from src.utils.logger import silence_tf

silence_tf()

from src.config import CFG  # noqa: E402
from src.data.loader import load_prepared  # noqa: E402

LAGS_FILE = CFG.results_dir / "best_lag_by_H.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["screen", "search", "cv", "final"])
    ap.add_argument("--H", type=int, nargs="*")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--tolerance", type=float)
    ap.add_argument("--es-frac", type=float)
    ap.add_argument("--n-jobs", type=int, help="procesos en paralelo para la grilla (CPU o GPU compartida)")
    ap.add_argument("--max-candidates", type=int)
    a = ap.parse_args()
    overrides = {
        "max_epochs": a.max_epochs, "batch_size": a.batch_size, "patience": a.patience,
        "tolerance": a.tolerance, "es_val_frac": a.es_frac, "n_jobs": a.n_jobs,
    }
    cfg = dataclasses.replace(CFG, **{k: v for k, v in overrides.items() if v is not None})
    values, dates, n_cv = load_prepared()

    if a.stage == "screen":
        from src.trainer.cv_trainer import screen_lags_baseline

        tab, best = screen_lags_baseline(values, n_cv, cfg)
        print(tab.round(0))
        print("Mejor lag por H:", best)
        cfg.results_dir.mkdir(parents=True, exist_ok=True)
        LAGS_FILE.write_text(json.dumps(best))
        return

    best_lag = {int(k): v for k, v in json.loads(LAGS_FILE.read_text()).items()}
    horizons = a.H or sorted(best_lag)

    if a.stage == "search":
        from src.search.runner import search_config

        for H in horizons:
            search_config(values, n_cv, best_lag[H], H, cfg, max_candidates=a.max_candidates)
    elif a.stage == "cv":
        from src.search.runner import best_architectures
        from src.trainer.cv_trainer import run_matrix

        arch_map, tab = best_architectures({H: best_lag[H] for H in horizons}, cfg)
        print(tab)
        run_matrix(values, n_cv, arch_map, horizons=tuple(horizons), cfg=cfg)
    elif a.stage == "final":
        import pandas as pd

        from src.search.runner import best_architectures
        from src.trainer.final import train_final

        arch_map, _ = best_architectures({H: best_lag[H] for H in horizons}, cfg)
        rows = [train_final(values, n_cv, best_lag[H], H, *arch_map[H], cfg=cfg)["metrics"] for H in horizons]
        out = pd.DataFrame(rows)
        out.to_csv(cfg.results_dir / "holdout_final_metrics.csv", index=False)
        print(out)


if __name__ == "__main__":
    main()
