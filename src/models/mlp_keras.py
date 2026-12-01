"""
mlp_keras
=========

MLP multisalida de Keras exactamente como lo pide el profesor (sección 4):

``Input(L)`` → [``Dense(units, relu)`` (+ ``Dropout``)] × n capas → ``Dense(H)``,
compilado con ``adam``, ``mse`` y ``RootMeanSquaredError``.

``train_mlp`` agrega el early stopping (``src.trainer.early_stopping``).
"""

import numpy as np
import tensorflow as tf

__all__ = ["build_mlp", "train_mlp", "train_mlp_fixed_epochs", "rmse_inference"]


def build_mlp(
    arquitectura: tuple[int, ...],
    dropout_mask: tuple[bool, ...],
    input_dim: int,
    n_outputs: int,
    dropout_rate: float = 0.5,
    steps_per_execution: int = 1,
) -> tf.keras.Model:
    """Construye y compila el MLP.

    Args:
        arquitectura: neuronas por capa oculta, p. ej. ``(128, 64)``.
        dropout_mask: un booleano por capa; ``True`` agrega ``Dropout(dropout_rate)`` tras esa capa.
        input_dim: número de lags L. n_outputs: horizonte H.
    """
    if len(arquitectura) != len(dropout_mask):
        raise ValueError("arquitectura y dropout_mask deben tener la misma longitud.")
    model = tf.keras.Sequential(name=f"mlp_{'-'.join(map(str, arquitectura))}")
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for units, use_do in zip(arquitectura, dropout_mask):
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        if use_do:
            model.add(tf.keras.layers.Dropout(dropout_rate))
    model.add(tf.keras.layers.Dense(n_outputs))
    # steps_per_execution solo agrupa lotes en una llamada al grafo (menos overhead); no cambia el algoritmo
    model.compile(
        optimizer="adam", loss="mse", metrics=[tf.keras.metrics.RootMeanSquaredError()],
        steps_per_execution=steps_per_execution,
    )
    return model


def train_mlp(
    arquitectura: tuple[int, ...],
    dropout_mask: tuple[bool, ...],
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    *,
    max_epochs: int = 300,
    batch_size: int = 32,
    patience: int = 20,
    tolerance: float = 1e-5,
    dropout_rate: float = 0.5,
    seed: int = 42,
    steps_per_execution: int = 1,
) -> tuple[tf.keras.Model, dict]:
    """Construye y entrena el MLP con early stopping (estilo brent).

    Args:
        X_fit, y_fit: 80 % cronológico del train (escalado). X_es, y_es: 20 % final, solo monitoreo.
        X_val, y_val: validación del fold; **no** afecta el entrenamiento, solo genera ``val_curve``.
        max_epochs, batch_size, patience, tolerance: parámetros del entrenamiento.

    Returns:
        ``(model, info)`` con el modelo en sus **mejores pesos** e ``info`` = ``train_curve``,
        ``es_curve``, ``val_curve`` (RMSE por época, escala estandarizada), ``best_epoch``,
        ``epochs_run`` y ``converged`` (True = se detuvo por early stopping).
    """
    from src.trainer.early_stopping import BrentEarlyStopping, ValCurve
    from src.utils.seed import set_seed

    tf.keras.backend.clear_session()
    set_seed(seed)
    model = build_mlp(arquitectura, dropout_mask, X_fit.shape[1], y_fit.shape[1], dropout_rate, steps_per_execution)
    es = BrentEarlyStopping(patience=patience, tolerance=tolerance, X_monitor=X_es, y_monitor=y_es)
    tr = ValCurve(X_fit, y_fit)  # RMSE de train en inferencia por época (no depende de los logs de Keras)
    callbacks = [es, tr]
    vc = None
    if X_val is not None and len(X_val):
        vc = ValCurve(X_val, y_val)
        callbacks.append(vc)
    hist = model.fit(
        X_fit, y_fit, validation_data=(X_es, y_es), epochs=max_epochs, batch_size=batch_size,
        shuffle=False, verbose=0, callbacks=callbacks,
    )
    keras_train = hist.history.get("root_mean_squared_error")
    info = {
        # Keras lo calcula con Dropout activo; si la versión no lo reporta se usa el de inferencia
        "train_curve": [float(v) for v in keras_train] if keras_train else tr.curve,
        "train_curve_inference": tr.curve,
        "es_curve": es.curve,
        "val_curve": vc.curve if vc else [],
        "best_epoch": int(es.best_epoch),
        "epochs_run": int(es.epochs_run),
        "converged": bool(es.converged),
    }
    return model, info


def train_mlp_fixed_epochs(
    arquitectura: tuple[int, ...],
    dropout_mask: tuple[bool, ...],
    X: np.ndarray,
    y: np.ndarray,
    epochs: int,
    *,
    batch_size: int = 32,
    dropout_rate: float = 0.5,
    seed: int = 42,
    steps_per_execution: int = 1,
) -> tuple[tf.keras.Model, dict]:
    """Reentrena desde cero con **todos** los datos durante ``epochs`` épocas (sin early stopping).

    Es la 2.ª fase del patrón habitual: el early stopping (fase 1, ``train_mlp``) solo decide
    ``best_epoch``; luego se reentrena con el train completo ese número de épocas.
    """
    from src.utils.seed import set_seed

    tf.keras.backend.clear_session()
    set_seed(seed)
    model = build_mlp(arquitectura, dropout_mask, X.shape[1], y.shape[1], dropout_rate, steps_per_execution)
    hist = model.fit(X, y, epochs=max(int(epochs), 1), batch_size=batch_size, shuffle=False, verbose=0)
    return model, {"refit_train_curve": [float(v) for v in hist.history.get("root_mean_squared_error", [])],
                   "refit_epochs": max(int(epochs), 1)}


def rmse_inference(model: tf.keras.Model, X: np.ndarray, y: np.ndarray) -> float:
    """RMSE en modo inferencia (Dropout apagado), escala estandarizada."""
    p = np.asarray(model(np.asarray(X, dtype="float32"), training=False))
    return float(np.sqrt(np.mean((np.asarray(y) - p) ** 2)))
