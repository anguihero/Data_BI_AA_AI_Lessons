"""Pruebas automáticas de fuga de datos (tabla de fugas de la base de conocimiento).

Cada función devuelve un diccionario con el resultado y lanza ``AssertionError``
si la prueba falla, para que el notebook se detenga antes de reportar cifras.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from imblearn.base import SamplerMixin
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.pipeline import Pipeline

from .config import TARGET
from .i18n import col, tr


def check_no_row_overlap(splits: dict[str, pd.DataFrame], feature_columns: list[str]) -> pd.DataFrame:
    """Cuenta filas con variables idénticas compartidas entre particiones (índice y contenido).

    Raises:
        AssertionError: si dos particiones comparten índice o filas idénticas.
    """
    hashes = {name: set(pd.util.hash_pandas_object(part[feature_columns], index=False)) for name, part in splits.items()}
    rows = []
    for a, b in combinations(splits, 2):
        shared_index = len(splits[a].index.intersection(splits[b].index))
        shared_rows = len(hashes[a] & hashes[b])
        rows.append({col("pair"): f"{a} - {b}", col("shared_indices"): shared_index, col("shared_identical_rows"): shared_rows})
    report = pd.DataFrame(rows).set_index(col("pair"))
    assert report[col("shared_indices")].sum() == 0, tr("Hay índices compartidos entre particiones", "Splits share index values")
    assert report[col("shared_identical_rows")].sum() == 0, tr("Hay filas idénticas en más de una partición", "Identical rows appear in more than one split")
    return report


def check_no_group_overlap(splits: dict[str, pd.DataFrame], group_columns: list[str]) -> pd.DataFrame:
    """Cuenta grupos (filas idénticas en ``group_columns``, p. ej. sin ``Time``) compartidos entre particiones.

    Detecta casi duplicados que la prueba de filas exactas no ve: el mismo cargo
    repetido a otra hora.

    Raises:
        AssertionError: si algún grupo aparece en más de una partición.
    """
    keys = {name: set(pd.util.hash_pandas_object(part[group_columns], index=False)) for name, part in splits.items()}
    rows = [{col("pair"): f"{a} - {b}", col("shared_groups"): len(keys[a] & keys[b])} for a, b in combinations(splits, 2)]
    report = pd.DataFrame(rows).set_index(col("pair"))
    assert report[col("shared_groups")].sum() == 0, tr(
        "Hay grupos de casi duplicados repartidos entre particiones", "Near-duplicate groups are spread across splits"
    )
    return report


def check_target_not_in_features(feature_columns: list[str], target: str = TARGET) -> dict[str, bool]:
    """La etiqueta (o derivados con su nombre) no puede ser una variable del modelo."""
    leaked = [c for c in feature_columns if target.lower() in c.lower()]
    assert not leaked, tr(f"Variables sospechosas de fuga por objetivo: {leaked}", f"Features suspected of target leakage: {leaked}")
    return {"target_excluded": True}


def check_preprocessor_fitted_on_train(pipeline: ImbPipeline, X_train: pd.DataFrame) -> dict[str, float | bool]:
    """Verifica que el escalador vio exactamente las filas de ``train`` y aprendió sus medias.

    Si el preprocesador se hubiera ajustado con todo el dataset, el número de
    muestras vistas y las medias no coincidirían con las de ``train``.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    scaler = preprocessor.named_transformers_["pca"]
    columns = preprocessor.transformers_[0][2]
    seen = int(np.asarray(scaler.n_samples_seen_).max())
    max_mean_gap = float(np.max(np.abs(scaler.mean_ - X_train[columns].mean().to_numpy())))
    result = {"n_samples_seen": seen, "n_train": len(X_train), "max_mean_gap": max_mean_gap}
    assert seen == len(X_train), tr(
        "El preprocesador no se ajustó con exactamente las filas de train", "The preprocessor was not fitted on exactly the train rows"
    )
    assert max_mean_gap < 1e-8, tr("Las medias del escalador no coinciden con las de train", "The scaler means do not match the train means")
    result["passed"] = True
    return result


def check_inference_pipeline(
    training_pipeline: ImbPipeline, inference_pipeline: Pipeline, X_eval: pd.DataFrame, atol: float = 1e-12
) -> dict[str, object]:
    """El pipeline exportado no contiene *samplers* y puntúa igual que el de entrenamiento.

    Garantiza que lo que se exporta (ONNX, joblib, MLflow) es el modelo evaluado,
    sin pasos de balanceo que en producción alterarían los datos. La tolerancia
    ``atol`` solo absorbe el orden de suma en paralelo (``n_jobs=-1`` en el bosque
    aleatorio da diferencias de 1 ulp, unos 2e-16, entre dos llamadas).
    """
    samplers = [name for name, step in inference_pipeline.steps if isinstance(step, SamplerMixin)]
    assert not samplers, tr(f"El pipeline de inferencia contiene samplers: {samplers}", f"The inference pipeline contains samplers: {samplers}")
    expected = training_pipeline.predict_proba(X_eval)[:, 1]
    actual = inference_pipeline.predict_proba(X_eval)[:, 1]
    assert len(actual) == len(X_eval), tr("El pipeline cambió el número de filas al predecir", "The pipeline changed the number of rows at prediction time")
    max_diff = float(np.max(np.abs(expected - actual)))
    assert max_diff <= atol, tr(
        f"El pipeline de inferencia no reproduce al de entrenamiento (max dif {max_diff:.2e})",
        f"The inference pipeline does not reproduce the training pipeline (max diff {max_diff:.2e})",
    )
    training_samplers = [name for name, step in training_pipeline.steps if isinstance(step, SamplerMixin)]
    return {"training_samplers": training_samplers, "inference_samplers": samplers, "max_abs_diff": max_diff, "passed": True}
