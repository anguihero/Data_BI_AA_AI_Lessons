"""Idioma de las salidas visibles: columnas de tablas, textos de gráficos y mensajes de log.

``es`` (por defecto) o ``en``. Cambia solo lo que lee una persona; los
identificadores técnicos no cambian con el idioma: claves y métricas de MLflow,
nombres de modelos, rutas de artefactos y nombres de variables.

Uso en un notebook, antes de llamar a cualquier función de ``src``::

    from src.i18n import set_language
    set_language("en")
"""

from __future__ import annotations

SUPPORTED_LANGUAGES: tuple[str, ...] = ("es", "en")
_STATE: dict[str, str] = {"language": "es"}

# Nombre canónico (clave) -> (columna en español, columna en inglés).
_COLUMNS: dict[str, tuple[str, str]] = {
    # Calidad de datos y EDA
    "dtype": ("tipo", "dtype"),
    "nulls": ("nulos", "nulls"),
    "nulls_pct": ("nulos_pct", "nulls_pct"),
    "unique_values": ("valores_unicos", "unique_values"),
    "mean": ("media", "mean"),
    "std": ("desv_est", "std"),
    "skewness": ("asimetria", "skewness"),
    "class": ("clase", "class"),
    "frauds": ("fraudes", "frauds"),
    "rate_pct": ("tasa_pct", "rate_pct"),
    "ci_low_pct": ("ic_bajo_pct", "ci_low_pct"),
    "ci_high_pct": ("ic_alto_pct", "ci_high_pct"),
    "feature": ("variable", "feature"),
    "oriented_auc": ("auc_orientada", "oriented_auc"),
    "direction": ("direccion", "direction"),
    "median_legit": ("mediana_legitima", "median_legit"),
    "median_fraud": ("mediana_fraude", "median_fraud"),
    "pair": ("par", "pair"),
    "best_single_auc": ("auc_mejor_individual", "best_single_auc"),
    "product_auc": ("auc_producto", "product_auc"),
    "gain": ("ganancia", "gain"),
    "amount_band": ("banda_monto", "amount_band"),
    # Grupos y particiones
    "groups": ("grupos", "groups"),
    "multi_row_groups": ("grupos_con_varias_filas", "multi_row_groups"),
    "rows_in_repeated_groups": ("filas_en_grupos_repetidos", "rows_in_repeated_groups"),
    "frauds_in_repeated_groups": ("fraudes_en_grupos_repetidos", "frauds_in_repeated_groups"),
    "max_group_size": ("tamano_maximo_grupo", "max_group_size"),
    "split": ("particion", "split"),
    "rows": ("filas", "rows"),
    "share": ("proporcion", "share"),
    "fraud_rate_pct": ("tasa_fraude_pct", "fraud_rate_pct"),
    "from_hour": ("desde_hora", "from_hour"),
    "to_hour": ("hasta_hora", "to_hour"),
    # Evaluación
    "metric": ("metrica", "metric"),
    "value": ("valor", "value"),
    "ci_low": ("ic_bajo", "ci_low"),
    "ci_high": ("ic_alto", "ci_high"),
    "difference": ("diferencia", "difference"),
    "share_no_improvement": ("prop_sin_mejora", "share_no_improvement"),
    "mean_pred": ("p_media", "mean_pred"),
    "observed_rate": ("tasa_observada", "observed_rate"),
    "group": ("grupo", "group"),
    "transactions": ("transacciones", "transactions"),
    "alerts": ("alertas", "alerts"),
    "recall_ci": ("recall_ic", "recall_ci"),
    "precision_ci": ("precision_ic", "precision_ci"),
    "evaluation": ("evaluacion", "evaluation"),
    "pr_auc_full": ("pr_auc_completo", "pr_auc_full"),
    "pr_auc_without": ("pr_auc_sin", "pr_auc_without"),
    # Pruebas de fuga y auditoría
    "shared_indices": ("indices_compartidos", "shared_indices"),
    "shared_identical_rows": ("filas_identicas_compartidas", "shared_identical_rows"),
    "shared_groups": ("grupos_compartidos", "shared_groups"),
    "n_artifacts": ("n_artefactos", "n_artifacts"),
    "missing": ("FALTA", "MISSING"),
}


def set_language(language: str) -> None:
    """Fija el idioma de las salidas visibles (``"es"`` o ``"en"``)."""
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language '{language}'. Use one of {SUPPORTED_LANGUAGES}.")
    _STATE["language"] = language


def get_language() -> str:
    """Idioma activo."""
    return _STATE["language"]


def tr(es: str, en: str) -> str:
    """Devuelve el texto en el idioma activo; los dos textos viven juntos en el código que los usa."""
    return en if _STATE["language"] == "en" else es


def col(key: str) -> str:
    """Nombre de columna (o valor de estado) en el idioma activo, a partir de su clave canónica."""
    es, en = _COLUMNS[key]
    return tr(es, en)
