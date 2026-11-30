"""
logger
======

Logger a archivo para no ensuciar la salida de los notebooks durante la grilla
(mismo patrón que brent_volatilidad).
"""

import logging
import os
from pathlib import Path

__all__ = ["setup_logger", "silence_tf"]


def setup_logger(name: str, log_dir: str | Path = "logs", level: int = logging.INFO) -> logging.Logger:
    """Crea (una sola vez) un logger que escribe en ``log_dir/name.log``."""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        fh = logging.FileHandler(log_path / f"{name}.log", mode="a")
        fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(fh)
    return logger


def silence_tf() -> None:
    """Silencia los mensajes informativos de TensorFlow (llamar antes de importar tf)."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
