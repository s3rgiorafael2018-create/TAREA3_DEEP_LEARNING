import dataclasses

import numpy as np
import pytest

from src.config import CFG
from src.trainer.trainers import GridSearchTrainer, default_search_space

pytest.importorskip("tensorflow")

RNG = np.random.default_rng(0)
VALUES = 100 + np.cumsum(RNG.normal(size=500))


def _space(**kw):
    return lambda: {**default_search_space(), "max_epochs": 3, "patience": 2, **kw}


def test_resume_ignores_rows_with_other_params(tmp_path):
    GridSearchTrainer(7, 7, tmp_path, search_space_fn=_space(max_epochs=2), max_candidates=2).run(VALUES, 440, verbose=False)
    t = GridSearchTrainer(7, 7, tmp_path, search_space_fn=_space(max_epochs=4), max_candidates=2)
    df = t.run(VALUES, 440, verbose=False)
    assert len(df) == 2 and df["signature"].nunique() == 1  # reentrenó con los nuevos parámetros


def test_gap_uses_inference_train_rmse(tmp_path):
    df = GridSearchTrainer(7, 7, tmp_path, search_space_fn=_space(), max_candidates=2).run(VALUES, 440, verbose=False)
    np.testing.assert_allclose(df["gap"], (df["last_train_rmse"] - df["best_val_rmse"]).abs())
    assert {"last_train_rmse_keras", "signature"} <= set(df.columns)


def test_parallel_equals_sequential(tmp_path):
    from src.search.runner import search_config

    cfg = dataclasses.replace(CFG, max_epochs=3, patience=2)
    a = search_config(VALUES, 440, 7, 7, dataclasses.replace(cfg, results_dir=tmp_path / "a", n_jobs=1),
                      max_candidates=4, verbose=False)
    b = search_config(VALUES, 440, 7, 7, dataclasses.replace(cfg, results_dir=tmp_path / "b", n_jobs=2),
                      max_candidates=4, verbose=False)
    k = ["arquitectura", "dropout_mask"]
    a, b = a.sort_values(k).reset_index(drop=True), b.sort_values(k).reset_index(drop=True)
    np.testing.assert_allclose(a["best_val_rmse"], b["best_val_rmse"])
    assert not list((tmp_path / "b").glob("*.part*"))  # parciales unidos y borrados


def test_final_refits_on_all_cv_windows(tmp_path):
    from src.trainer.final import train_final

    cfg = dataclasses.replace(CFG, max_epochs=3, patience=2, results_dir=tmp_path, app_dir=tmp_path / "app")
    out = train_final(VALUES, 440, 7, 7, (16,), (False,), cfg=cfg)
    m = out["metrics"]
    assert m["n_fit"] == m["n_train"] == 440 - 7 - 7 + 1
    assert m["refit_epochs"] == max(m["best_epoch"], 1)
    assert (tmp_path / "app" / "model_h7.keras").exists()
