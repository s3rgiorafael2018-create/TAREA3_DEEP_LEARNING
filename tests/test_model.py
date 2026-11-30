import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from src.models.mlp_keras import build_mlp  # noqa: E402


@pytest.mark.parametrize("H", [7, 14, 21, 28])
def test_mlp_multioutput_shape(H):
    m = build_mlp((32, 16), (True, False), input_dim=14, n_outputs=H)
    assert m.output_shape == (None, H)
    assert m.predict(np.random.rand(5, 14), verbose=0).shape == (5, H)


def test_dropout_layers_follow_mask():
    m = build_mlp((32, 32, 32), (True, False, True), 7, 7)
    kinds = [type(layer).__name__ for layer in m.layers]
    assert kinds == ["Dense", "Dropout", "Dense", "Dense", "Dropout", "Dense"]
