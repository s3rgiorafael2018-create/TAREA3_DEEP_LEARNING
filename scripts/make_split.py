"""Genera data/processed/btc_cv.csv y btc_holdout.csv (hold-out final del 10 %).

Uso (desde la raíz TAREA3_DEEP_LEARNING):  python -m scripts.make_split
"""
import json

from src.data.holdout import split_holdout
from src.data.loader import ROOT, add_features, load_btc

HOLDOUT_FRAC = 0.10
OUT = ROOT / "data" / "processed"


def main() -> None:
    df = load_btc()
    cv, hold = split_holdout(df, HOLDOUT_FRAC)
    OUT.mkdir(parents=True, exist_ok=True)
    # Features solo sobre el tramo CV; el hold-out se guarda en crudo (OHLCV).
    add_features(cv).to_csv(OUT / "btc_cv.csv")
    hold.to_csv(OUT / "btc_holdout.csv")
    meta = {
        "holdout_frac": HOLDOUT_FRAC,
        "n_total": len(df), "n_cv": len(cv), "n_holdout": len(hold),
        "cv_start": str(cv.index.min().date()), "cv_end": str(cv.index.max().date()),
        "holdout_start": str(hold.index.min().date()), "holdout_end": str(hold.index.max().date()),
        "cv_close_min": float(cv["close"].min()), "cv_close_max": float(cv["close"].max()),
        "holdout_close_min": float(hold["close"].min()), "holdout_close_max": float(hold["close"].max()),
    }
    (OUT / "split_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
