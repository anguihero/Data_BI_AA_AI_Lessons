"""Exportación del pipeline de inferencia a ONNX y joblib, con validación en onnxruntime.

El modelo ONNX recibe una entrada por variable (tensor ``float32`` de forma
``[N, 1]``) y devuelve ``label`` y ``probabilities``. Incluye el preprocesamiento:
quien lo consuma solo necesita calcular las variables de ``src.features``.
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from lightgbm import LGBMClassifier
from skl2onnx import convert_sklearn, update_registered_converter
from skl2onnx.common.data_types import FloatTensorType
from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes
from sklearn.pipeline import Pipeline

from .i18n import tr
from .logging_utils import get_logger

logger = get_logger("export")

TARGET_OPSET: dict[str, int] = {"": 17, "ai.onnx.ml": 3}
_LIGHTGBM_CONVERTER_REGISTERED = False


def register_lightgbm_converter() -> None:
    """Registra en skl2onnx el convertidor de LightGBM de onnxmltools (una sola vez)."""
    global _LIGHTGBM_CONVERTER_REGISTERED
    if _LIGHTGBM_CONVERTER_REGISTERED:
        return
    from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm

    update_registered_converter(
        LGBMClassifier,
        "LightGbmLGBMClassifier",
        calculate_linear_classifier_output_shapes,
        convert_lightgbm,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )
    _LIGHTGBM_CONVERTER_REGISTERED = True


def export_onnx(inference_pipeline: Pipeline, feature_names: list[str], path: Path) -> Path:
    """Convierte el pipeline de inferencia (sin *samplers*) a ONNX y lo guarda.

    Args:
        inference_pipeline: ``preprocessor -> model`` ya ajustado.
        feature_names: columnas de entrada, en el orden del ``ColumnTransformer``.
        path: archivo ``.onnx`` de salida.
    """
    register_lightgbm_converter()
    model = inference_pipeline.steps[-1][1]
    initial_types = [(name, FloatTensorType([None, 1])) for name in feature_names]
    onnx_model = convert_sklearn(
        inference_pipeline,
        initial_types=initial_types,
        options={id(model): {"zipmap": False}},
        target_opset=TARGET_OPSET,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(onnx_model.SerializeToString())
    logger.info(tr("ONNX guardado en %s (%.1f MB)", "ONNX saved to %s (%.1f MB)"), path, path.stat().st_size / 1e6)
    return path


def onnx_feeds(X: pd.DataFrame) -> dict[str, np.ndarray]:
    """Entradas para onnxruntime: una matriz ``float32`` ``[N, 1]`` por columna."""
    return {column: X[[column]].to_numpy(dtype=np.float32) for column in X.columns}


def onnx_predict_proba(path: Path, X: pd.DataFrame) -> np.ndarray:
    """Probabilidad de fraude según el modelo ONNX."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outputs = session.run(["probabilities"], onnx_feeds(X))
    return outputs[0][:, 1]


def validate_onnx(
    path: Path,
    inference_pipeline: Pipeline,
    X: pd.DataFrame,
    threshold: float,
    atol: float = 1e-4,
) -> dict[str, float | bool]:
    """Compara ONNX contra scikit-learn en las mismas filas.

    ONNX trabaja en ``float32`` y scikit-learn en ``float64``: se esperan
    diferencias mínimas. Se reporta el máximo, la proporción de filas fuera de
    ``atol``, el acuerdo de la decisión con el umbral de validación y la latencia.
    """
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = onnx_feeds(X)
    start = time.perf_counter()
    onnx_proba = session.run(["probabilities"], feeds)[0][:, 1]
    latency_ms = 1000 * (time.perf_counter() - start)
    sklearn_proba = inference_pipeline.predict_proba(X)[:, 1]
    diff = np.abs(onnx_proba - sklearn_proba)
    decision_agreement = float(np.mean((onnx_proba >= threshold) == (sklearn_proba >= threshold)))
    result: dict[str, float | bool] = {
        "rows": float(len(X)),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "share_rows_above_atol": float(np.mean(diff > atol)),
        "decision_agreement": decision_agreement,
        "latency_ms_per_1k_rows": latency_ms / len(X) * 1000,
    }
    result["passed"] = bool(result["share_rows_above_atol"] <= 1e-3 and decision_agreement >= 0.999)
    log = logger.info if result["passed"] else logger.warning
    log(
        tr(
            "Validación ONNX %s | max|dif|=%.2e | filas>atol=%.4f %% | acuerdo de decisión=%.4f %%",
            "ONNX validation %s | max|diff|=%.2e | rows>atol=%.4f %% | decision agreement=%.4f %%",
        ),
        "OK" if result["passed"] else tr("CON DIFERENCIAS", "WITH DIFFERENCES"),
        result["max_abs_diff"],
        100 * result["share_rows_above_atol"],
        100 * decision_agreement,
    )
    return result


def save_joblib(inference_pipeline: Pipeline, path: Path) -> Path:
    """Guarda el pipeline de inferencia con joblib (compresión ligera)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(inference_pipeline, path, compress=3)
    logger.info(tr("joblib guardado en %s (%.1f MB)", "joblib saved to %s (%.1f MB)"), path, path.stat().st_size / 1e6)
    return path
