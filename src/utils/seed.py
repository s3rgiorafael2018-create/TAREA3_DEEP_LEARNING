"""
seed
====

Reproducibilidad: fija semillas de ``random``, ``numpy`` y TensorFlow.
"""

import random

import numpy as np

__all__ = ["set_seed"]


def set_seed(seed: int = 42) -> None:
    """Fija las semillas globales. Importa TensorFlow de forma perezosa."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        # Ops deterministas: mismo resultado en serie, en paralelo y entre corridas (también en GPU).
        tf.config.experimental.enable_op_determinism()
    except ImportError:  # sklearn-only
        pass
