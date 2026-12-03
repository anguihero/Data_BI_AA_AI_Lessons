"""Análisis exploratorio: tablas de calidad, tasas con intervalo y gráficos por clase.

Las funciones de gráficos devuelven la figura y su tabla gemela (los valores
dibujados), para que ningún dato quede solo en el color.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from .config import TARGET
from .viz import CLASS_COLORS, CLASS_LABELS, INK, diverging_cmap

AMOUNT_BAND_EDGES: list[float] = [-np.inf, 0.0, 10.0, 100.0, 500.0, np.inf]
AMOUNT_BAND_LABELS: list[str] = ["0", "0-10", "10-100", "100-500", ">500"]


def amount_band(amount: pd.Series) -> pd.Series:
    """Bandas de monto fijas e interpretables para negocio (no dependen de los datos)."""
    return pd.cut(amount, bins=AMOUNT_BAND_EDGES, labels=AMOUNT_BAND_LABELS, right=True)


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Tipo, nulos, cardinalidad y resumen numérico de cada columna."""
    numeric = df.select_dtypes("number")
    report = pd.DataFrame(
        {
            "tipo": df.dtypes.astype(str),
            "nulos": df.isna().sum(),
            "nulos_pct": 100 * df.isna().mean(),
            "valores_unicos": df.nunique(),
        }
    )
    report["min"] = numeric.min()
    report["max"] = numeric.max()
    report["media"] = numeric.mean()
    report["desv_est"] = numeric.std()
    report["asimetria"] = numeric.skew()
    return report


def class_balance_table(y: pd.Series) -> pd.DataFrame:
    """Conteo y porcentaje de cada clase, más la razón legítimas por fraude."""
    counts = y.value_counts().sort_index()
    table = pd.DataFrame({"clase": [CLASS_LABELS[int(i)] for i in counts.index], "n": counts.to_numpy()})
    table["pct"] = 100 * table["n"] / table["n"].sum()
    table.attrs["ratio_legit_por_fraude"] = float(counts.get(0, 0) / max(counts.get(1, 1), 1))
    return table


def wilson_interval(successes: np.ndarray | int, trials: np.ndarray | int, confidence: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de Wilson para una proporción; se comporta bien con tasas cercanas a 0."""
    k = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    z = stats.norm.ppf(0.5 + confidence / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n > 0, k / n, np.nan)
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    # Con p = 0 o p = 1 el redondeo puede dejar el límite a ~1e-17 fuera de [0, 1].
    return np.clip(center - half, 0.0, 1.0), np.clip(center + half, 0.0, 1.0)


def rate_by_group(df: pd.DataFrame, group: str, target: str = TARGET, confidence: float = 0.95) -> pd.DataFrame:
    """Tasa de fraude por grupo con intervalo de Wilson (en porcentaje)."""
    grouped = df.groupby(group, observed=True)[target].agg(n="size", fraudes="sum")
    low, high = wilson_interval(grouped["fraudes"].to_numpy(), grouped["n"].to_numpy(), confidence)
    grouped["tasa_pct"] = 100 * grouped["fraudes"] / grouped["n"]
    grouped["ic_bajo_pct"] = 100 * low
    grouped["ic_alto_pct"] = 100 * high
    return grouped


def univariate_discrimination(df: pd.DataFrame, features: list[str], target: str = TARGET) -> pd.DataFrame:
    """Separación univariada entre clases: AUC orientada (>= 0,5), estadístico KS y medianas por clase."""
    y = df[target].to_numpy()
    rows = []
    for feature in features:
        values = df[feature].to_numpy()
        auc = roc_auc_score(y, values)
        ks = stats.ks_2samp(values[y == 1], values[y == 0]).statistic
        rows.append(
            {
                "variable": feature,
                "auc_orientada": max(auc, 1 - auc),
                "direccion": "mayor en fraude" if auc >= 0.5 else "menor en fraude",
                "ks": ks,
                "mediana_legitima": float(np.median(values[y == 0])),
                "mediana_fraude": float(np.median(values[y == 1])),
            }
        )
    return pd.DataFrame(rows).sort_values("auc_orientada", ascending=False).reset_index(drop=True)


def interaction_check(df: pd.DataFrame, pairs: list[tuple[str, str]], target: str = TARGET) -> pd.DataFrame:
    """¿El producto de dos variables separa mejor que la mejor de ellas sola? (AUC orientada)."""
    y = df[target].to_numpy()

    def oriented_auc(values: np.ndarray) -> float:
        auc = roc_auc_score(y, values)
        return max(auc, 1 - auc)

    rows = []
    for a, b in pairs:
        best_single = max(oriented_auc(df[a].to_numpy()), oriented_auc(df[b].to_numpy()))
        product = oriented_auc((df[a] * df[b]).to_numpy())
        rows.append({"par": f"{a} x {b}", "auc_mejor_individual": best_single, "auc_producto": product, "ganancia": product - best_single})
    return pd.DataFrame(rows)


def plot_class_balance(y: pd.Series) -> plt.Figure:
    """Barras horizontales del conteo por clase; el fraude casi no se ve, y ese es el mensaje."""
    table = class_balance_table(y)
    fig, ax = plt.subplots(figsize=(8, 2.4))
    colors = [CLASS_COLORS[0], CLASS_COLORS[1]]
    ax.barh(table["clase"], table["n"], color=colors, height=0.55)
    for i, row in table.iterrows():
        ax.text(row["n"], i, f"  {row['n']:,.0f} ({row['pct']:.3f} %)", va="center", color=INK["primary"], fontsize=9)
    ratio = table.attrs["ratio_legit_por_fraude"]
    ax.set_title(f"El fraude es el {table['pct'].iloc[1]:.3f} % de las transacciones: 1 de cada {ratio + 1:,.0f}")
    ax.set_xlabel("Transacciones")
    ax.set_xlim(0, table["n"].max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def plot_distributions_by_class(
    df: pd.DataFrame, features: list[str], target: str = TARGET, ncols: int = 4, bins: int = 50
) -> plt.Figure:
    """Histogramas de densidad por clase (pequeños múltiplos); la densidad compara formas pese al desbalance.

    El rango de cada panel cubre los percentiles 0,5-99,5 de **cada** clase por separado,
    y los valores fuera de ese rango se omiten (no se recortan al borde): recortar con
    los percentiles globales, dominados por las legítimas, apilaría los fraudes en los
    extremos y fabricaría picos falsos. Las variables discretas (pocos valores enteros)
    usan un bin por valor.
    """
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.6 * nrows), squeeze=False)
    for ax, feature in zip(axes.ravel(), features):
        values = df[feature]
        by_class = {cls: values[df[target] == cls].dropna() for cls in (0, 1)}
        low = min(np.percentile(v, 0.5) for v in by_class.values() if len(v))
        high = max(np.percentile(v, 99.5) for v in by_class.values() if len(v))
        is_discrete = values.nunique() <= 30 and np.allclose(values.dropna() % 1, 0)
        edges = np.arange(np.floor(low), np.ceil(high) + 2) - 0.5 if is_discrete else np.linspace(low, high, bins + 1)
        for cls in (0, 1):
            class_values = by_class[cls]
            ax.hist(
                class_values[(class_values >= edges[0]) & (class_values <= edges[-1])],
                bins=edges,
                density=True,
                histtype="step",
                linewidth=1.6,
                color=CLASS_COLORS[cls],
                label=CLASS_LABELS[cls],
            )
        ax.set_title(feature, fontsize=10)
        ax.set_yticks([])
    for ax in axes.ravel()[len(features):]:
        ax.set_visible(False)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2)
    fig.suptitle("Densidad por clase (rango: percentiles 0,5-99,5 de cada clase)", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_boxplots_by_class(df: pd.DataFrame, features: list[str], target: str = TARGET, ncols: int = 4) -> plt.Figure:
    """Boxplots por clase (pequeños múltiplos), sin dibujar atípicos para no saturar."""
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
    for ax, feature in zip(axes.ravel(), features):
        data = [df.loc[df[target] == cls, feature].to_numpy() for cls in (0, 1)]
        parts = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True, medianprops={"color": INK["primary"]})
        for patch, cls in zip(parts["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[cls])
            patch.set_alpha(0.85)
            patch.set_edgecolor("#ffffff")
        ax.set_xticks([1, 2], [CLASS_LABELS[0], CLASS_LABELS[1]])
        ax.set_title(feature, fontsize=10)
    for ax in axes.ravel()[len(features):]:
        ax.set_visible(False)
    fig.suptitle("Boxplots por clase (sin atípicos dibujados)", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, features: list[str], title: str) -> tuple[plt.Figure, pd.DataFrame]:
    """Matriz de correlación de Spearman con mapa divergente centrado en 0."""
    corr = df[features].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(corr.to_numpy(), cmap=diverging_cmap(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(features)), features, rotation=90, fontsize=8)
    ax.set_yticks(range(len(features)), features, fontsize=8)
    ax.grid(False)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, label="rho de Spearman")
    ax.set_title(title)
    fig.tight_layout()
    return fig, corr


def plot_rate_by_hour(df: pd.DataFrame, target: str = TARGET) -> tuple[plt.Figure, pd.DataFrame]:
    """Volumen por hora y tasa de fraude por hora con IC de Wilson, en dos paneles (sin doble eje)."""
    table = rate_by_group(df, "hour", target)
    peak = table["tasa_pct"].idxmax()
    fig, (ax_volume, ax_rate) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, height_ratios=[1, 1.3])
    ax_volume.bar(table.index, table["n"], color=CLASS_COLORS[0], width=0.8)
    ax_volume.set_ylabel("Transacciones")
    ax_volume.set_title("Volumen de transacciones por hora")
    ax_rate.fill_between(table.index, table["ic_bajo_pct"], table["ic_alto_pct"], color=CLASS_COLORS[1], alpha=0.18, linewidth=0)
    ax_rate.plot(table.index, table["tasa_pct"], color=CLASS_COLORS[1], marker="o", markersize=4)
    ax_rate.set_ylabel("Tasa de fraude (%)")
    ax_rate.set_xlabel("Hora del día (supuesto: segundo 0 = medianoche)")
    ax_rate.set_xticks(range(0, 24, 2))
    ax_rate.set_title(
        f"De madrugada el volumen cae y la tasa de fraude sube: pico a las {peak} h "
        f"({table.loc[peak, 'tasa_pct']:.2f} %, IC95 % {table.loc[peak, 'ic_bajo_pct']:.2f}-{table.loc[peak, 'ic_alto_pct']:.2f})"
    )
    fig.tight_layout()
    return fig, table


def plot_rate_by_amount_band(df: pd.DataFrame, target: str = TARGET) -> tuple[plt.Figure, pd.DataFrame]:
    """Tasa de fraude por banda de monto con IC de Wilson (punto + barra de error)."""
    frame = df.assign(banda_monto=amount_band(df["Amount"]))
    table = rate_by_group(frame, "banda_monto", target)
    positions = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    errors = np.vstack([table["tasa_pct"] - table["ic_bajo_pct"], table["ic_alto_pct"] - table["tasa_pct"]])
    ax.errorbar(positions, table["tasa_pct"], yerr=errors, fmt="o", color=CLASS_COLORS[1], ecolor=CLASS_COLORS[1], capsize=4, markersize=7)
    ax.set_xticks(positions, table.index.astype(str))
    ax.set_xlabel("Banda de monto (unidades monetarias del dataset)")
    ax.set_ylabel("Tasa de fraude (%)")
    top = table["tasa_pct"].idxmax()
    ax.set_title(f"La banda de monto '{top}' concentra la mayor tasa de fraude ({table.loc[top, 'tasa_pct']:.2f} %)")
    fig.tight_layout()
    return fig, table
