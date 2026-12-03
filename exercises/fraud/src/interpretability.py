"""Explicabilidad con SHAP del pipeline de inferencia.

SHAP describe cómo usa el *modelo* las variables; no dice qué causa el fraude.
Las variables ``V1``-``V28`` son componentes PCA anónimas: su importancia no se
traduce a una regla de negocio sin el mapa de componentes del proveedor.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from .i18n import col, tr
from .logging_utils import get_logger
from .viz import save_figure

logger = get_logger("shap")


def explain_pipeline(
    inference_pipeline: Pipeline,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
    explainer_kind: str,
) -> shap.Explanation:
    """Valores SHAP de la clase fraude sobre el espacio transformado del preprocesador.

    Ambos explicadores son *interventional*: el valor base ``E[f(X)]`` es la
    puntuación media del modelo sobre ``X_background`` (datos reales de ``train``).
    El modo *path-dependent* de ``TreeExplainer`` usaría los conteos ponderados de
    los nodos; con ``class_weight`` o SMOTE eso da un valor base irreal (p. ej. 0,5
    con ``balanced_subsample``) que hace engañosas las gráficas *waterfall*.

    Args:
        inference_pipeline: ``preprocessor -> model`` ajustado.
        X_background: muestra de referencia de ``train`` (unas centenas de filas bastan).
        X_explain: filas a explicar.
        explainer_kind: ``"tree"`` (``TreeExplainer``) o ``"linear"`` (``LinearExplainer``).

    Returns:
        ``shap.Explanation`` 2D (filas x variables) con nombres de variables.
        Unidades: log-odds para LightGBM y regresión logística; probabilidad para árboles de scikit-learn.
    """
    preprocessor = inference_pipeline.named_steps["preprocessor"]
    model = inference_pipeline.steps[-1][1]
    feature_names = list(preprocessor.get_feature_names_out())
    explain_matrix = preprocessor.transform(X_explain)
    background = preprocessor.transform(X_background)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    if explainer_kind == "tree":
        explainer = shap.TreeExplainer(model, data=masker, feature_perturbation="interventional", model_output="raw")
        explanation = explainer(explain_matrix)
    elif explainer_kind == "linear":
        explanation = shap.LinearExplainer(model, masker)(explain_matrix)
    else:
        raise ValueError(tr(f"Explicador SHAP no soportado: {explainer_kind}", f"Unsupported SHAP explainer: {explainer_kind}"))

    values = explanation.values
    base_values = np.asarray(explanation.base_values)
    if values.ndim == 3:  # árboles de scikit-learn: (filas, variables, clases) -> clase 1
        values = values[:, :, 1]
        base_values = base_values[:, 1] if base_values.ndim == 2 else base_values
    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=explain_matrix,
        feature_names=feature_names,
    )


def shap_importance_table(explanation: shap.Explanation) -> pd.DataFrame:
    """Importancia global: media del valor absoluto SHAP por variable, ordenada."""
    importance = np.abs(explanation.values).mean(axis=0)
    return (
        pd.DataFrame({col("feature"): explanation.feature_names, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )


def plot_shap_summary(explanation: shap.Explanation, path: Path, title: str, max_display: int = 15) -> Path:
    """Beeswarm global (dirección y magnitud por variable)."""
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.5, 6.5)
    fig.axes[0].set_title(title, loc="left", fontsize=11)
    saved = save_figure(fig, path)
    return saved


def plot_shap_bar(explanation: shap.Explanation, path: Path, title: str, max_display: int = 15) -> Path:
    """Barras de importancia global (media del |SHAP|)."""
    plt.figure()
    shap.plots.bar(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.5, 6.0)
    fig.axes[0].set_title(title, loc="left", fontsize=11)
    return save_figure(fig, path)


def plot_shap_waterfall(explanation_row: shap.Explanation, path: Path, title: str, max_display: int = 12) -> Path:
    """Waterfall local: cómo cada variable empuja la puntuación de una transacción."""
    plt.figure()
    shap.plots.waterfall(explanation_row, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.5, 5.8)
    fig.axes[0].set_title(title, loc="left", fontsize=11)
    return save_figure(fig, path)


def select_local_cases(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, int | None]:
    """Posiciones de un fraude detectado (el de mayor puntuación) y de un falso negativo (el de menor).

    El falso negativo de menor puntuación es el que el modelo "no vio" en absoluto:
    el caso más instructivo para buscar variables que falten.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    detected = np.flatnonzero((y_true == 1) & (y_score >= threshold))
    missed = np.flatnonzero((y_true == 1) & (y_score < threshold))
    return {
        "true_positive": int(detected[np.argmax(y_score[detected])]) if detected.size else None,
        "false_negative": int(missed[np.argmin(y_score[missed])]) if missed.size else None,
    }
