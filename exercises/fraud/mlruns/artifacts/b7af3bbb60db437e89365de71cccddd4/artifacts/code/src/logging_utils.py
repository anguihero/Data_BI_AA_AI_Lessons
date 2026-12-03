"""Logging del proyecto: consola + archivo en ``logs/`` y un medidor de tiempo por etapa."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .i18n import tr

LOGGER_NAME = "fraud"
_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(log_dir: Path, level: int = logging.INFO, name: str = LOGGER_NAME) -> logging.Logger:
    """Configura el logger raíz del proyecto con salida a consola y a un archivo con fecha.

    Es idempotente: al re-ejecutar la celda del notebook se reemplazan los handlers
    en lugar de duplicar cada línea.

    Args:
        log_dir: carpeta donde se escribe ``fraud_<fecha>.log``.
        level: nivel mínimo de log.
        name: nombre del logger raíz del proyecto.

    Returns:
        El logger configurado. Los módulos de ``src`` usan ``get_logger`` y heredan sus handlers.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT, _DATE_FORMAT)
    log_file = log_dir / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.log"
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.info(tr("Log de la ejecución en %s", "Run log at %s"), log_file)
    return logger


def get_logger(module: str) -> logging.Logger:
    """Logger hijo de ``fraud`` para un módulo (hereda handlers y nivel)."""
    return logging.getLogger(f"{LOGGER_NAME}.{module}")


def current_log_file(name: str = LOGGER_NAME) -> Path | None:
    """Ruta del archivo de log activo, útil para registrarlo como artefacto."""
    for handler in logging.getLogger(name).handlers:
        if isinstance(handler, logging.FileHandler):
            return Path(handler.baseFilename)
    return None


@contextmanager
def log_step(logger: logging.Logger, step: str) -> Iterator[None]:
    """Registra inicio, fin y duración de una etapa; si falla, registra la traza y re-lanza."""
    logger.info(tr("INICIO | %s", "START  | %s"), step)
    start = time.perf_counter()
    try:
        yield
    except Exception:
        logger.exception(tr("FALLA  | %s", "FAILED | %s"), step)
        raise
    logger.info(tr("FIN    | %s (%.1f s)", "END    | %s (%.1f s)"), step, time.perf_counter() - start)
