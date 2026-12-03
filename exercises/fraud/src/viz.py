"""Estilo gráfico común: paleta validada (daltonismo y contraste), tintas de texto y guardado.

Paleta: instancia de referencia de la skill ``dataviz``. Los colores categóricos
siguen a la entidad (clase o modelo) y nunca al orden de un ranking.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

from .i18n import tr

# Categóricos en orden fijo (pares adyacentes validados para daltonismo).
CATEGORICAL: list[str] = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = {"primary": "#191919", "secondary": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "neutral": "#efefef"}
CLASS_COLORS: dict[int, str] = {0: CATEGORICAL[0], 1: CATEGORICAL[1]}
SEQUENTIAL_BLUE: list[str] = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]


def class_label(cls: int) -> str:
    """Nombre de la clase en el idioma activo (0 = legítima, 1 = fraude)."""
    return tr("Legítima", "Legitimate") if int(cls) == 0 else tr("Fraude", "Fraud")


def sequential_cmap() -> LinearSegmentedColormap:
    """Mapa secuencial de un solo tono (azul claro -> oscuro) para magnitudes."""
    return LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL_BLUE)


def diverging_cmap() -> LinearSegmentedColormap:
    """Mapa divergente azul <-> rojo con gris neutro en el centro (para correlaciones)."""
    colors = ["#0e3d7e", "#338ced", "#9dc8f7", INK["neutral"], "#f5a3a3", "#ec4647", "#a52a2b"]
    return LinearSegmentedColormap.from_list("div_blue_red", colors)


def model_colors(model_names: list[str]) -> dict[str, str]:
    """Asigna a cada modelo un color fijo según su orden en el registro (no según su desempeño)."""
    return {name: CATEGORICAL[i % len(CATEGORICAL)] for i, name in enumerate(model_names)}


def apply_style() -> None:
    """Aplica el estilo: marcas finas, rejilla tenue y sólida, títulos alineados a la izquierda."""
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": INK["axis"],
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": INK["grid"],
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlecolor": INK["primary"],
            "axes.labelcolor": INK["secondary"],
            "axes.labelsize": 10,
            "xtick.color": INK["secondary"],
            "ytick.color": INK["secondary"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "text.color": INK["primary"],
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
            "lines.linewidth": 2.0,
            "axes.prop_cycle": cycler(color=CATEGORICAL),
            "figure.titlesize": 13,
            "figure.titleweight": "semibold",
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Guarda la figura en PNG (fondo blanco, recorte ajustado) y devuelve la ruta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="#ffffff")
    return path
