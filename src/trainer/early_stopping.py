"""
early_stopping
==============

Early stopping al estilo de ``brent_volatilidad/src/models/dl_base.py``:

* El train de cada fold se parte **cronológicamente** 80/20 (``es_val_frac``). El 20 % final
  (``es``) solo sirve para decidir cuándo parar; la validación del fold queda intacta para las
  métricas y la selección, y el hold-out nunca se usa.
* Se **purgan** las ventanas del 80 % cuyo input o target cae dentro del rango de targets
  del 20 % de monitoreo (embargo), para que no haya fuga entre ambos.
* Callback ``BrentEarlyStopping``: si la pérdida de monitoreo no mejora más de ``tolerance``
  durante ``patience`` épocas, se detiene y se restauran los mejores pesos. Marca ``converged``
  igual que brent (``False`` = llegó a ``max_epochs`` sin disparar el early stopping).
"""

import numpy as np

__all__ = ["early_stopping_split", "BrentEarlyStopping", "ValCurve"]


def early_stopping_split(
    X_idx: np.ndarray, y_idx: np.ndarray, es_frac: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parte las ventanas de train en (fit, monitoreo) por orden temporal, con purga.

    Returns:
        ``X_fit, y_fit, X_es, y_es`` (índices).
    """
    if not 0 < es_frac < 1:
        raise ValueError("es_frac debe estar en (0, 1).")
    order = np.argsort(X_idx[:, 0], kind="stable")
    X_idx, y_idx = X_idx[order], y_idx[order]
    n_es = max(1, int(round(len(X_idx) * es_frac)))
    X_es, y_es = X_idx[-n_es:], y_idx[-n_es:]
    X_rest, y_rest = X_idx[:-n_es], y_idx[:-n_es]
    es_target_start = y_es.min()
    keep = np.maximum(X_rest.max(axis=1), y_rest.max(axis=1)) < es_target_start
    if keep.sum() == 0:
        raise ValueError("No quedan ventanas de ajuste tras la purga; reduce es_val_frac.")
    return X_rest[keep], y_rest[keep], X_es, y_es


try:
    import tensorflow as tf

    _Callback = tf.keras.callbacks.Callback
except ImportError:  # permite importar el módulo sin TF (tests de split)
    tf = None
    _Callback = object


class BrentEarlyStopping(_Callback):
    """Paciencia + tolerancia + restauración de mejores pesos (equivalente al bucle de brent)."""

    def __init__(self, patience: int = 20, tolerance: float = 1e-5, monitor: str = "val_loss",
                 X_monitor: np.ndarray | None = None, y_monitor: np.ndarray | None = None):
        super().__init__()
        self.patience, self.tolerance, self.monitor = patience, tolerance, monitor
        # Respaldo: algunas versiones de Keras 3 (p. ej. 3.5 con steps_per_execution > 1) dejan `logs`
        # vacío; entonces la pérdida de monitoreo (MSE) se calcula aquí mismo sobre (X_monitor, y_monitor).
        self.X_monitor = None if X_monitor is None else np.asarray(X_monitor, dtype="float32")
        self.y_monitor = None if y_monitor is None else np.asarray(y_monitor, dtype="float32")
        self.curve: list[float] = []  # RMSE de monitoreo por época (inferencia)

    def on_train_begin(self, logs=None):
        self.best, self.best_epoch, self.wait = np.inf, 0, 0
        self.best_weights, self.converged, self.epochs_run = None, False, 0

    def _monitor_value(self, logs) -> float:
        if logs and self.monitor in logs:
            return float(logs[self.monitor])
        if self.X_monitor is None:
            raise KeyError(f"'{self.monitor}' no está en los logs de Keras y no se pasó X_monitor/y_monitor.")
        p = np.asarray(self.model(self.X_monitor, training=False))
        return float(np.mean((self.y_monitor - p) ** 2))

    def on_epoch_end(self, epoch, logs=None):
        self.epochs_run = epoch + 1
        current = self._monitor_value(logs)
        self.curve.append(float(np.sqrt(current)))
        if self.best - current > self.tolerance:
            self.best, self.best_epoch, self.wait = current, epoch + 1, 0
            self.best_weights = self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.converged = True
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)


class ValCurve(_Callback):
    """Registra por época el RMSE (escala estandarizada) sobre la validación del fold.

    No influye en el entrenamiento: solo produce la ``val_curve`` del protocolo del profesor.
    """

    def __init__(self, X_val: np.ndarray, y_val: np.ndarray):
        super().__init__()
        self.X_val, self.y_val = np.asarray(X_val, dtype="float32"), np.asarray(y_val, dtype="float32")
        self.curve: list[float] = []

    def on_epoch_end(self, epoch, logs=None):
        # llamada directa (sin el overhead de .predict en cada época)
        p = np.asarray(self.model(self.X_val, training=False))
        self.curve.append(float(np.sqrt(np.mean((self.y_val - p) ** 2))))
