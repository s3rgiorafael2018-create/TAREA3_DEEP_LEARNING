"""
baseline
========

``MLPRegressor`` de scikit-learn: **solo baseline de referencia** (sección 5), con los
hiperparámetros del borrador del profesor.
"""

from sklearn.neural_network import MLPRegressor

__all__ = ["build_baseline"]


def build_baseline(hidden: tuple[int, ...] = (64, 32), max_iter: int = 300, random_state: int = 0) -> MLPRegressor:
    """MLPRegressor multisalida (sklearn acepta ``y`` 2D de forma nativa)."""
    return MLPRegressor(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=random_state)
