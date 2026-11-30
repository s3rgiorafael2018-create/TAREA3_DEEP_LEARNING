import numpy as np
import pytest

from src.trainer.trainers import GridSearchTrainer, default_search_space


def test_space_validation(tmp_path):
    with pytest.raises(ValueError):
        GridSearchTrainer(7, 7, tmp_path, search_space_fn=lambda: {"learning_rate": 1e-3})
    with pytest.raises(ValueError):
        GridSearchTrainer(7, 7, tmp_path, search_space_fn=lambda: {**default_search_space(), "max_capas": 2})
    t = GridSearchTrainer(7, 7, tmp_path)
    assert t.n_candidates == 584 and t.cfg.results_dir == tmp_path


def test_grid_trainer_runs_and_selects(tmp_path):
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(0)
    values = 100 + np.cumsum(rng.normal(size=500))
    space = {**default_search_space(), "max_epochs": 3, "patience": 2}
    t = GridSearchTrainer(7, 7, tmp_path, search_space_fn=lambda: space, max_candidates=3)
    df = t.run(values, n_cv=440, verbose=False)
    assert len(df) == 3 and (tmp_path / "architecture_search_lag7_h7.csv").exists()
    arch, mask = t.best_arch_
    assert isinstance(arch, tuple) and len(arch) == len(mask)
    assert len(t.run(values, n_cv=440, verbose=False)) == 3  # reanuda sin repetir
