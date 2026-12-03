"""Configuración central: rutas del proyecto, semilla y parámetros del experimento.

Todo valor que cambie el resultado vive aquí (o en variables de entorno), no
disperso en el notebook. Variables de entorno admitidas:

- ``FRAUD_DATA_PATH``: ruta alternativa a ``creditcard.csv``.
- ``FRAUD_DATA_SOURCE``: ``auto`` (por defecto), ``kaggle`` o ``synthetic``.
- ``FRAUD_MLFLOW_BACKEND``: ``sqlite`` (por defecto) o ``file``.

El idioma de las salidas (``language``: ``es`` o ``en``) no cambia las cifras: solo
los textos y, para ``en``, las carpetas de modelos y figuras (``models/en``,
``reports/figures/en``), para que las dos versiones del notebook no se pisen.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .i18n import SUPPORTED_LANGUAGES, tr

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
RANDOM_STATE: int = 42
TARGET: str = "Class"
PRIMARY_METRIC: str = "pr_auc"


@dataclass(frozen=True)
class ProjectPaths:
    """Rutas del proyecto, resueltas desde la raíz para que el notebook funcione desde cualquier carpeta."""

    root: Path
    raw_data: Path
    processed_dir: Path
    models_dir: Path
    logs_dir: Path
    mlruns_dir: Path
    figures_dir: Path

    @classmethod
    def from_root(
        cls, root: Path | None = None, raw_data: Path | str | None = None, language: str = "es"
    ) -> "ProjectPaths":
        """Construye las rutas a partir de la raíz del proyecto.

        Args:
            root: raíz del proyecto; por defecto, la carpeta que contiene ``src/``.
            raw_data: ruta del CSV; si se omite se usa ``FRAUD_DATA_PATH`` o ``data/raw/creditcard.csv``.
            language: idioma del notebook; si no es ``es``, modelos y figuras van a una subcarpeta con su código.
        """
        base = Path(root) if root is not None else PROJECT_ROOT
        env_path = os.getenv("FRAUD_DATA_PATH")
        if raw_data is not None:
            raw = Path(raw_data)
        elif env_path:
            raw = Path(env_path)
        else:
            raw = base / "data" / "raw" / "creditcard.csv"
        suffix = () if language == "es" else (language,)
        return cls(
            root=base,
            raw_data=raw,
            processed_dir=base / "data" / "processed",
            models_dir=base.joinpath("models", *suffix),
            logs_dir=base / "logs",
            mlruns_dir=base / "mlruns",
            figures_dir=base.joinpath("reports", "figures", *suffix),
        )

    def ensure_dirs(self) -> None:
        """Crea las carpetas de salida si no existen."""
        for path in (self.processed_dir, self.models_dir, self.logs_dir, self.mlruns_dir, self.figures_dir):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ExperimentConfig:
    """Parámetros del experimento. Cambiarlos cambia las cifras: quedan registrados en MLflow."""

    experiment_name: str = "credit-card-fraud-detection"
    random_state: int = RANDOM_STATE
    train_size: float = 0.70
    val_size: float = 0.15
    test_size: float = 0.15
    data_source: str = "auto"  # auto | kaggle | synthetic
    synthetic_n_samples: int = 100_000
    synthetic_fraud_rate: float = 0.00173
    threshold_strategy: str = "f1"  # f1 | recall
    target_recall: float = 0.80
    n_bootstrap: int = 1000
    ci_level: float = 0.95
    shap_sample_size: int = 2000
    onnx_atol: float = 1e-4
    prefer_gpu: bool = True
    mlflow_backend: str = "sqlite"  # sqlite | file
    language: str = "es"  # es | en (solo textos y carpetas de salida)

    @classmethod
    def from_env(cls, **overrides: object) -> "ExperimentConfig":
        """Crea la configuración leyendo las variables de entorno documentadas en el módulo."""
        values: dict[str, object] = {
            "data_source": os.getenv("FRAUD_DATA_SOURCE", cls.data_source),
            "mlflow_backend": os.getenv("FRAUD_MLFLOW_BACKEND", cls.mlflow_backend),
        }
        values.update(overrides)
        config = cls(**values)  # type: ignore[arg-type]
        config.validate()
        return config

    def validate(self) -> None:
        """Falla temprano si la configuración es incoherente."""
        total = self.train_size + self.val_size + self.test_size
        if abs(total - 1.0) > 1e-9:
            raise ValueError(tr(f"Las proporciones de la partición deben sumar 1 y suman {total:.3f}", f"Split proportions must sum to 1; they sum to {total:.3f}"))
        if self.data_source not in {"auto", "kaggle", "synthetic"}:
            raise ValueError(tr(f"data_source inválido: {self.data_source}", f"Invalid data_source: {self.data_source}"))
        if self.threshold_strategy not in {"f1", "recall"}:
            raise ValueError(tr(f"threshold_strategy inválido: {self.threshold_strategy}", f"Invalid threshold_strategy: {self.threshold_strategy}"))
        if self.mlflow_backend not in {"sqlite", "file"}:
            raise ValueError(tr(f"mlflow_backend inválido: {self.mlflow_backend}", f"Invalid mlflow_backend: {self.mlflow_backend}"))
        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError(tr(f"language inválido: {self.language}", f"Invalid language: {self.language}"))
