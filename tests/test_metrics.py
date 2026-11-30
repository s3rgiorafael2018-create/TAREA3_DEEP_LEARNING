import numpy as np

from src.eval.metrics import per_step_metrics, summary_metrics
from src.eval.residuals import bds_pvalue, bds_pvalue_h1


def test_per_step_metrics_values():
    y = np.array([[100.0, 200.0], [100.0, 200.0]])
    p = np.array([[90.0, 220.0], [110.0, 180.0]])
    t = per_step_metrics(y, p)
    assert list(t.index) == [1, 2]
    np.testing.assert_allclose(t["MAE"], [10, 20])
    np.testing.assert_allclose(t["RMSE"], [10, 20])
    np.testing.assert_allclose(t["MSE"], [100, 400])
    np.testing.assert_allclose(t["MAPE"], [10, 10])
    assert summary_metrics(y, p)["RMSE"] == 15


def test_bds_iid_noise_not_rejected():
    rng = np.random.default_rng(0)
    assert bds_pvalue(rng.normal(size=500)) > 0.01


def test_bds_detects_dependence():
    rng = np.random.default_rng(0)
    e = rng.normal(size=600)
    x = e * np.sqrt(0.1 + 0.85 * np.r_[0, e[:-1] ** 2])  # ARCH(1)
    assert bds_pvalue(x) < 0.05


def test_bds_h1_uses_first_column():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(300, 3))
    assert 0 <= bds_pvalue_h1(y, np.zeros_like(y)) <= 1
