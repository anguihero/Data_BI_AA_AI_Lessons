"""Métricas, umbral, intervalos bootstrap, comparación pareada, calibración y subgrupos.

Métrica principal: PR-AUC (*average precision*). Con 0,17 % de fraude la
ROC-AUC y la exactitud se ven altas aunque el modelo sea poco útil; la PR-AUC
parte de la prevalencia y castiga los falsos positivos.
"""

from __future__ import annotations

from collections.abc import Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from tqdm import tqdm

from .eda import wilson_interval
from .i18n import col, tr
from .viz import CLASS_COLORS, INK, sequential_cmap

REQUIRED_METRICS: tuple[str, ...] = ("pr_auc", "roc_auc", "f1", "precision", "recall", "specificity", "mcc")
EXTRA_METRICS: tuple[str, ...] = ("fpr", "brier", "precision_at_recall")


def best_threshold(y_true: np.ndarray, y_score: np.ndarray, strategy: str = "f1", target_recall: float = 0.80) -> float:
    """Umbral de decisión elegido en validación.

    Args:
        strategy: ``"f1"`` maximiza F1; ``"recall"`` maximiza la precisión con recall >= ``target_recall``.

    Returns:
        Umbral; se predice fraude cuando ``score >= umbral``.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision, recall = precision[:-1], recall[:-1]
    if strategy == "f1":
        denom = precision + recall
        f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
        index = int(np.argmax(f1))
    elif strategy == "recall":
        feasible = np.flatnonzero(recall >= target_recall)
        index = int(feasible[np.argmax(precision[feasible])]) if feasible.size else 0
    else:
        raise ValueError(tr(f"Estrategia de umbral desconocida: {strategy}", f"Unknown threshold strategy: {strategy}"))
    return float(thresholds[index])


def precision_at_recall(y_true: np.ndarray, y_score: np.ndarray, target_recall: float = 0.80) -> float:
    """Máxima precisión alcanzable con recall >= ``target_recall`` (lectura operativa del fraude)."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    feasible = recall >= target_recall
    return float(precision[feasible].max()) if feasible.any() else 0.0


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Matriz de confusión como diccionario ``{tn, fp, fn, tp}``."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _threshold_metrics(tn: float, fp: float, fn: float, tp: float) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mcc_denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_denom if mcc_denom else 0.0
    return {"precision": precision, "recall": recall, "specificity": specificity, "fpr": 1 - specificity, "f1": f1, "mcc": float(mcc)}


def classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    target_recall: float = 0.80,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Las 7 métricas pedidas más FPR, Brier y precisión a recall fijo.

    PR-AUC, ROC-AUC, Brier y precisión a recall fijo no dependen del umbral; F1,
    precisión, recall, especificidad, FPR y MCC sí (umbral fijado en validación).

    Args:
        y_score: puntuación de ranking (logit o probabilidad, ver ``training.score_pipeline``).
        threshold: umbral en la misma escala que ``y_score``.
        y_proba: probabilidad de fraude para el Brier; si se omite se usa ``y_score``.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    proba = np.asarray(y_proba) if y_proba is not None else y_score
    counts = confusion_counts(y_true, (y_score >= threshold).astype(int))
    metrics = {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        **_threshold_metrics(counts["tn"], counts["fp"], counts["fn"], counts["tp"]),
        "brier": float(brier_score_loss(y_true, proba)),
        "precision_at_recall": precision_at_recall(y_true, y_score, target_recall),
    }
    return metrics


def _stratified_bootstrap(y_true: np.ndarray, n_boot: int, random_state: int) -> Iterator[np.ndarray]:
    """Índices bootstrap estratificados: conserva el número de fraudes en cada remuestreo."""
    rng = np.random.default_rng(random_state)
    positives = np.flatnonzero(y_true == 1)
    negatives = np.flatnonzero(y_true == 0)
    for _ in range(n_boot):
        yield np.concatenate(
            [rng.choice(positives, positives.size, replace=True), rng.choice(negatives, negatives.size, replace=True)]
        )


def bootstrap_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
    desc: str = "Bootstrap",
) -> pd.DataFrame:
    """Intervalos percentil (bootstrap estratificado) de las 7 métricas con umbral fijo.

    El umbral se mantiene fijo (el de validación): el intervalo refleja la
    variabilidad de la muestra de evaluación, no la del ajuste del modelo.
    ``y_score`` puede ser logit o probabilidad (solo cuenta el orden y el umbral).
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    y_pred = (y_score >= threshold).astype(int)
    samples: list[dict[str, float]] = []
    for idx in tqdm(_stratified_bootstrap(y_true, n_boot, random_state), total=n_boot, desc=desc, leave=False, mininterval=2.0):
        yt, ys, yp = y_true[idx], y_score[idx], y_pred[idx]
        tp = float(np.sum((yp == 1) & (yt == 1)))
        fp = float(np.sum((yp == 1) & (yt == 0)))
        fn = float(np.sum((yp == 0) & (yt == 1)))
        tn = float(np.sum((yp == 0) & (yt == 0)))
        samples.append(
            {
                "pr_auc": average_precision_score(yt, ys),
                "roc_auc": roc_auc_score(yt, ys),
                **_threshold_metrics(tn, fp, fn, tp),
            }
        )
    boot = pd.DataFrame(samples)
    counts = confusion_counts(y_true, y_pred)
    point = {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        **_threshold_metrics(counts["tn"], counts["fp"], counts["fn"], counts["tp"]),
    }
    alpha = (1 - ci) / 2
    rows = []
    for metric in REQUIRED_METRICS:
        rows.append(
            {
                col("metric"): metric,
                col("value"): point[metric],
                col("ci_low"): float(boot[metric].quantile(alpha)),
                col("ci_high"): float(boot[metric].quantile(1 - alpha)),
            }
        )
    return pd.DataFrame(rows).set_index(col("metric"))


def bootstrap_pr_auc_samples(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, random_state: int = 42) -> np.ndarray:
    """Distribución bootstrap estratificada de la PR-AUC (para intervalos y diferencias entre muestras)."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    return np.array([average_precision_score(y_true[idx], y_score[idx]) for idx in _stratified_bootstrap(y_true, n_boot, random_state)])


def bootstrap_ci(
    y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, ci: float = 0.95, random_state: int = 42
) -> dict[str, float]:
    """Intervalo bootstrap estratificado de la PR-AUC."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    values = bootstrap_pr_auc_samples(y_true, y_score, n_boot, random_state)
    alpha = (1 - ci) / 2
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        col("ci_low"): float(np.quantile(values, alpha)),
        col("ci_high"): float(np.quantile(values, 1 - alpha)),
    }


def paired_bootstrap_difference(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """Diferencia de PR-AUC (A - B) con bootstrap pareado: ambos modelos se evalúan en los mismos remuestreos.

    Returns:
        Diferencia observada, intervalo percentil y ``prop_sin_mejora``: la proporción
        de remuestreos en que A no supera a B. Es una medida descriptiva de estabilidad,
        **no** un valor p (el bootstrap no se generó bajo la hipótesis nula); la
        decisión se toma con el intervalo.
    """
    y_true = np.asarray(y_true)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    diffs = np.array(
        [
            average_precision_score(y_true[idx], score_a[idx]) - average_precision_score(y_true[idx], score_b[idx])
            for idx in _stratified_bootstrap(y_true, n_boot, random_state)
        ]
    )
    alpha = (1 - ci) / 2
    return {
        col("difference"): float(average_precision_score(y_true, score_a) - average_precision_score(y_true, score_b)),
        col("ci_low"): float(np.quantile(diffs, alpha)),
        col("ci_high"): float(np.quantile(diffs, 1 - alpha)),
        col("share_no_improvement"): float(np.mean(diffs <= 0)),
    }


def plot_confusion_matrix(counts: dict[str, int], title: str) -> plt.Figure:
    """Matriz de confusión con conteos y porcentaje por fila (clase real)."""
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]], dtype=float)
    row_pct = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow(row_pct, cmap=sequential_cmap(), vmin=0, vmax=1)
    labels = [[tr("VN", "TN"), "FP"], ["FN", tr("VP", "TP")]]
    for i in range(2):
        for j in range(2):
            color = "#ffffff" if row_pct[i, j] > 0.55 else INK["primary"]
            pct = 100 * row_pct[i, j]
            pct_text = f"{pct:.3f} %" if 0 < pct < 1 else f"{pct:.1f} %"
            ax.text(j, i, f"{labels[i][j]}\n{int(matrix[i, j]):,}\n{pct_text}", ha="center", va="center", color=color, fontsize=10)
    ax.set_xticks([0, 1], [tr("Pred. legítima", "Pred. legitimate"), tr("Pred. fraude", "Pred. fraud")])
    ax.set_yticks([0, 1], [tr("Real legítima", "Actual legitimate"), tr("Real fraude", "Actual fraud")])
    ax.grid(False)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    colors: dict[str, str],
    prevalence: float,
    title: str,
) -> plt.Figure:
    """Curvas precisión-recall por modelo; la prevalencia (modelo sin información) como línea de referencia."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for name, (y_true, y_score) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        ax.plot(recall, precision, color=colors[name], linewidth=2, label=f"{name} (PR-AUC {ap:.3f})", drawstyle="steps-post")
    ax.axhline(prevalence, color=INK["secondary"], linewidth=1, label=tr(f"Sin información (prevalencia {prevalence:.4f})", f"No skill (prevalence {prevalence:.4f})"))
    ax.set_xlabel(tr("Recall (fraudes detectados)", "Recall (frauds detected)"))
    ax.set_ylabel(tr("Precisión (alertas que son fraude)", "Precision (alerts that are fraud)"))
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_metric_with_ci(table: pd.DataFrame, value: str, low: str, high: str, title: str, xlabel: str) -> plt.Figure:
    """Punto + intervalo por modelo (una sola serie, un solo color)."""
    ordered = table.sort_values(value)
    positions = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(ordered) + 1.4))
    errors = np.vstack([ordered[value] - ordered[low], ordered[high] - ordered[value]])
    ax.errorbar(ordered[value], positions, xerr=errors, fmt="o", color=CLASS_COLORS[0], capsize=4, markersize=7)
    for pos, (_, row) in zip(positions, ordered.iterrows()):
        ax.text(row[high], pos, f"  {row[value]:.3f} [{row[low]:.3f}, {row[high]:.3f}]", va="center", fontsize=9, color=INK["secondary"])
    ax.set_yticks(positions, ordered.index)
    ax.set_xlabel(xlabel)
    ax.set_xlim(0, min(1.0, ordered[high].max() + 0.25))
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def calibration_table(y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10, min_count: int = 1) -> pd.DataFrame:
    """Probabilidad media predicha frente a tasa observada por bins uniformes en [0, 1], con IC de Wilson.

    Se muestran todos los bins con datos (``min_count=1``): los bins intermedios
    tienen pocas filas pero contienen la zona del umbral, y su IC ancho lo deja claro.
    """
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(y_score)})
    frame["bin"] = pd.cut(frame["p"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    frauds, mean_pred = col("frauds"), col("mean_pred")
    table = frame.groupby("bin", observed=True).agg(**{"n": ("y", "size"), frauds: ("y", "sum"), mean_pred: ("p", "mean")})
    table = table[table["n"] >= min_count].copy()
    low, high = wilson_interval(table[frauds].to_numpy(), table["n"].to_numpy())
    table[col("observed_rate")] = table[frauds] / table["n"]
    table[col("ci_low")] = low
    table[col("ci_high")] = high
    return table


def plot_calibration(y_true: np.ndarray, y_score: np.ndarray, title: str) -> tuple[plt.Figure, pd.DataFrame]:
    """Diagrama de fiabilidad: si los puntos caen bajo la diagonal, el modelo sobreestima el riesgo."""
    table = calibration_table(y_true, y_score)
    observed, mean_pred, low, high = col("observed_rate"), col("mean_pred"), col("ci_low"), col("ci_high")
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], color=INK["axis"], linewidth=1, label=tr("Calibración perfecta", "Perfect calibration"))
    errors = np.vstack([table[observed] - table[low], table[high] - table[observed]])
    errors = np.clip(errors, 0.0, None)  # en p = 1 el límite superior puede quedar 1 ulp por debajo de la tasa
    ax.errorbar(table[mean_pred], table[observed], yerr=errors, fmt="o", color=CLASS_COLORS[1], capsize=3, markersize=6, label=tr("Bin del modelo (IC95 % Wilson)", "Model bin (95% Wilson CI)"))
    for _, row in table.iterrows():
        # Los puntos sobre el eje x se etiquetan por encima para no chocar con las marcas del eje.
        offset = (4, 8) if row[observed] < 0.08 else (6, -12)
        ax.annotate(f"n={int(row['n']):,}", (row[mean_pred], row[observed]), textcoords="offset points", xytext=offset, fontsize=8, color=INK["secondary"], rotation=0)
    ax.set_xlabel(tr("Probabilidad media predicha", "Mean predicted probability"))
    ax.set_ylabel(tr("Tasa de fraude observada", "Observed fraud rate"))
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="upper left")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig, table


def subgroup_metrics(
    groups: pd.Series, y_true: np.ndarray, y_score: np.ndarray, threshold: float, confidence: float = 0.95
) -> pd.DataFrame:
    """Recall y precisión por subgrupo, con IC de Wilson y número de fraudes (para leer el peor grupo)."""
    frame = pd.DataFrame({"group": groups.to_numpy(), "y": np.asarray(y_true), "pred": (np.asarray(y_score) >= threshold).astype(int)})
    rows = []
    for group, part in frame.groupby("group", observed=True):
        tp = int(((part["pred"] == 1) & (part["y"] == 1)).sum())
        frauds = int(part["y"].sum())
        flagged = int(part["pred"].sum())
        recall_low, recall_high = wilson_interval(tp, frauds, confidence) if frauds else (np.nan, np.nan)
        prec_low, prec_high = wilson_interval(tp, flagged, confidence) if flagged else (np.nan, np.nan)
        rows.append(
            {
                col("group"): str(group),
                col("transactions"): len(part),
                col("frauds"): frauds,
                col("alerts"): flagged,
                "recall": tp / frauds if frauds else np.nan,
                col("recall_ci"): f"[{float(recall_low):.2f}, {float(recall_high):.2f}]" if frauds else "n/a",
                "precision": tp / flagged if flagged else np.nan,
                col("precision_ci"): f"[{float(prec_low):.2f}, {float(prec_high):.2f}]" if flagged else "n/a",
            }
        )
    return pd.DataFrame(rows).set_index(col("group"))
