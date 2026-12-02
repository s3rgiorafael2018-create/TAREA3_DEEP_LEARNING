import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("tensorflow")
from fastapi.testclient import TestClient  # noqa: E402

from app.api import app  # noqa: E402

client = TestClient(app)

ROOT = Path(__file__).resolve().parents[1]
HORIZONS = [7, 14, 21, 28]
# Número de lags que espera el modelo desplegado para cada horizonte (mejor lag por H).
N_LAGS = {H: json.loads((ROOT / "app" / f"meta_h{H}.json").read_text())["lag"] for H in HORIZONS}
CLOSE = pd.read_csv(ROOT / "data" / "btc_1d_data_2018_to_2025.csv")["Close"].to_numpy(float)


def _lags(H):
    return CLOSE[-N_LAGS[H]:].tolist()


@pytest.mark.parametrize("H", HORIZONS)
def test_predict_endpoint(H):
    response = client.post("/predict", json={"lags": _lags(H), "horizon": H})
    assert response.status_code == 200
    data = response.json()
    assert data["horizon"] == H
    assert "prediction" in data
    assert isinstance(data["prediction"], list)
    assert len(data["prediction"]) == H
    assert all(isinstance(v, float) for v in data["prediction"])
    # Pronóstico en USD y en un rango razonable respecto del último precio
    last = _lags(H)[-1]
    assert all(0.5 * last < v < 1.5 * last for v in data["prediction"])


def test_invalid_horizon():
    response = client.post("/predict", json={"lags": [1.0] * 14, "horizon": 10})
    assert response.status_code == 422


@pytest.mark.parametrize("H", HORIZONS)
def test_wrong_number_of_lags(H):
    response = client.post("/predict", json={"lags": [1.0] * (N_LAGS[H] + 1), "horizon": H})
    assert response.status_code == 422
    assert str(N_LAGS[H]) in response.json()["detail"]


@pytest.mark.parametrize("bad", [[], [100.0] * 13 + [0.0], [100.0] * 13 + [-5.0]])
def test_invalid_lags(bad):
    assert client.post("/predict", json={"lags": bad, "horizon": 7}).status_code == 422


def test_default_horizon_is_7():
    response = client.post("/predict", json={"lags": _lags(7)})
    assert response.status_code == 200
    assert len(response.json()["prediction"]) == 7


def test_health_and_models():
    assert client.get("/health").json()["status"] == "ok"
    info = {m["horizon"]: m["n_lags"] for m in client.get("/models").json()}
    assert info == N_LAGS


@pytest.mark.parametrize("H", HORIZONS)
def test_api_reproduces_holdout_predictions(H):
    """La API reproduce las predicciones de hold-out guardadas por el pipeline (misma desnormalización)."""
    path = ROOT / "results" / "exec_4" / "final" / "predictions" / f"final_lag{N_LAGS[H]}_h{H}.npz"
    if not path.exists():
        pytest.skip("predicciones del hold-out no disponibles")
    d = np.load(path)
    for i in (0, len(d["holdout_yidx"]) // 2, -1):
        t0 = int(d["holdout_yidx"][i, 0])
        lags = CLOSE[t0 - N_LAGS[H]:t0].tolist()
        pred = client.post("/predict", json={"lags": lags, "horizon": H}).json()["prediction"]
        np.testing.assert_allclose(pred, d["holdout_pred"][i], rtol=1e-5)
