import pandas as pd

from src.search.grid import architecture_space, dropout_masks, grid_size, parse_tuple, select_best, top_k


def test_grid_size_matches_spec():
    assert len(architecture_space()) == 84
    assert grid_size() == 584
    assert sum(len(dropout_masks(len(a))) for a in architecture_space()) == 584


def test_dropout_masks():
    m = dropout_masks(3)
    assert len(m) == 8 and len(set(m)) == 8 and (False, False, False) in m


def test_selection_filters_gap_ratio_and_never_uses_holdout():
    df = pd.DataFrame({
        "arquitectura": ["(32,)", "(64,)", "(128,)"], "dropout_mask": ["(False,)", "(True,)", "(False,)"],
        "best_val_rmse": [0.10, 0.20, 0.30], "gap_ratio": [0.50, 0.10, 0.05], "holdout_rmse": [0.01, 0.9, 0.001],
    })
    best = select_best(df)
    assert best["arquitectura"] == "(64,)"  # el de menor val entre los balanceados, ignora holdout
    assert list(top_k(df)["arquitectura"]) == ["(64,)", "(128,)"]
    assert parse_tuple(best["dropout_mask"]) == (True,)
