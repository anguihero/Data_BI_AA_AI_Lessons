"""Ingeniería de variables *sin estado* (fila a fila).

Ninguna transformación de este módulo aprende parámetros de los datos: aplicarla
antes o después de partir da el mismo resultado y no puede filtrar información
de validación o prueba. Lo que sí aprende (escalado, balanceo) vive en el
pipeline y se ajusta solo con ``train``.

Supuesto declarado: ``Time`` son segundos desde la primera transacción del
dataset. Se asume que el segundo 0 coincide con la medianoche; el valle de
volumen entre las horas 1 y 6 es consistente con ese supuesto, pero no está
documentado por el proveedor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGET
from .data import PCA_COLUMNS
from .i18n import tr

SECONDS_PER_DAY = 86_400
SECONDS_PER_HOUR = 3_600
NIGHT_HOURS: tuple[int, int] = (2, 5)  # inclusivo; elegido con el EDA de train (sección 2.5)

AMOUNT_FEATURES: list[str] = ["amount_log"]
FLAG_AND_CYCLIC_FEATURES: list[str] = ["amount_is_zero", "hour_sin", "hour_cos", "is_night"]
ENGINEERED_FEATURES: list[str] = AMOUNT_FEATURES + FLAG_AND_CYCLIC_FEATURES
MODEL_FEATURES: list[str] = PCA_COLUMNS + ENGINEERED_FEATURES
DROPPED_RAW_FEATURES: list[str] = ["Time", "Amount"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las variables derivadas sin modificar el DataFrame original.

    - ``amount_log``: ``log1p(Amount)``; el monto tiene cola larga (asimetría fuerte).
    - ``amount_is_zero``: transacciones de monto 0 (verificaciones de tarjeta) tienen
      una tasa de fraude varias veces mayor en ``train``.
    - ``hour_sin`` / ``hour_cos``: hora del día como variable cíclica (23 h y 0 h quedan cerca).
    - ``is_night``: horas 2 a 5, donde la tasa de fraude de ``train`` es más alta.

    ``Time`` y ``Amount`` crudos se conservan para el EDA y los subgrupos, pero no
    entran al modelo: ``Time`` es un contador de los dos días del dataset que no
    se repite en producción.
    """
    out = df.copy()
    seconds_of_day = np.mod(out["Time"].to_numpy(dtype=float), SECONDS_PER_DAY)
    hour = np.floor(seconds_of_day / SECONDS_PER_HOUR)
    angle = 2.0 * np.pi * seconds_of_day / SECONDS_PER_DAY
    out["hour"] = hour.astype("int64")
    out["amount_log"] = np.log1p(out["Amount"].to_numpy(dtype=float))
    out["amount_is_zero"] = (out["Amount"] == 0).astype("float64")
    out["hour_sin"] = np.sin(angle)
    out["hour_cos"] = np.cos(angle)
    out["is_night"] = ((hour >= NIGHT_HOURS[0]) & (hour <= NIGHT_HOURS[1])).astype("float64")
    return out


def split_xy(df: pd.DataFrame, features: list[str] | None = None, target: str = TARGET) -> tuple[pd.DataFrame, pd.Series]:
    """Separa variables del modelo y objetivo; todas las variables quedan en ``float64``."""
    columns = features or MODEL_FEATURES
    if target in columns:
        raise ValueError(tr("La variable objetivo no puede estar entre las variables del modelo", "The target cannot be one of the model features"))
    return df[columns].astype("float64"), df[target].astype("int64")
