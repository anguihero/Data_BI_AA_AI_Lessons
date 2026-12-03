"""Utilidades de MLflow: configuración local, etiquetas, registro de artefactos y auditoría.

Backend por defecto: SQLite dentro de ``mlruns/`` (``mlruns/mlflow.db``) con los
artefactos en ``mlruns/artifacts``. Desde MLflow 3.x el backend de solo archivos
(``./mlruns``) está en modo mantenimiento y lanza una excepción salvo que se
active ``MLFLOW_ALLOW_FILE_STORE=true``; se conserva como opción ``backend="file"``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from .i18n import col, tr
from .logging_utils import get_logger

logger = get_logger("mlflow")

MAX_PARAM_LENGTH = 6000


def setup_mlflow(mlruns_dir: Path, experiment_name: str, backend: str = "sqlite") -> tuple[str, str]:
    """Configura el tracking local y crea (o recupera) el experimento.

    Args:
        mlruns_dir: carpeta local de tracking (``mlruns/``).
        experiment_name: nombre del experimento.
        backend: ``"sqlite"`` (recomendado) o ``"file"`` (heredado).

    Returns:
        ``(tracking_uri, experiment_id)``.
    """
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    mlruns_dir = Path(mlruns_dir).resolve()
    artifacts_dir = mlruns_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if backend == "sqlite":
        tracking_uri = f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
        artifact_location: str | None = artifacts_dir.as_uri()
    elif backend == "file":
        os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
        tracking_uri = mlruns_dir.as_uri()
        artifact_location = None
    else:
        raise ValueError(tr(f"Backend de MLflow desconocido: {backend}", f"Unknown MLflow backend: {backend}"))
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    logger.info(
        tr("MLflow listo | tracking=%s | experimento=%s (id %s)", "MLflow ready | tracking=%s | experiment=%s (id %s)"),
        tracking_uri, experiment_name, experiment_id,
    )
    return tracking_uri, experiment_id


def ui_command(tracking_uri: str, project_root: Path, port: int = 5000) -> str:
    """Comando exacto para abrir la interfaz de MLflow desde la raíz del proyecto."""
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///"))
        try:
            relative = db_path.relative_to(Path(project_root).resolve()).as_posix()
            uri = f"sqlite:///{relative}"
        except ValueError:
            uri = tracking_uri
    else:
        uri = tracking_uri
    return f'mlflow ui --backend-store-uri "{uri}" --port {port}'


def flatten_params(params: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Convierte parámetros a texto plano apto para ``mlflow.log_params`` (recorta valores largos)."""
    flat: dict[str, str] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_params(value, prefix=f"{name}."))
            continue
        if callable(value) or hasattr(value, "fit"):
            text = type(value).__name__
        else:
            text = str(value)
        flat[name] = text[:MAX_PARAM_LENGTH]
    return flat


def log_split_metrics(metrics: dict[str, float], split: str) -> None:
    """Registra métricas con prefijo de partición (``train_pr_auc``, ``val_recall``...)."""
    mlflow.log_metrics({f"{split}_{name}": float(value) for name, value in metrics.items() if np.isfinite(value)})


def log_figure(fig: plt.Figure, artifact_file: str, close: bool = False) -> None:
    """Registra una figura como PNG en el run activo."""
    mlflow.log_figure(fig, artifact_file)
    if close:
        plt.close(fig)


def _skops_trusted_types(model: Any) -> list[str]:
    """Tipos que ``skops`` no reconoce por defecto (p. ej. LightGBM) en un modelo que entrenamos nosotros."""
    import skops.io as sio

    return sio.get_untrusted_types(data=sio.dumps(model))


def log_inference_model(
    inference_pipeline: Pipeline,
    X_example: pd.DataFrame,
    pip_requirements: list[str],
    metadata: dict[str, Any] | None = None,
    name: str = "model",
) -> str:
    """Registra el pipeline de inferencia en formato nativo de MLflow (``mlflow.sklearn``, serialización skops).

    El *pyfunc* se registra con ``predict_proba``: quien lo cargue con
    ``mlflow.pyfunc.load_model`` recibe probabilidades (no la etiqueta a 0.5) y
    aplica el umbral de ``metadata["threshold_probability"]``.

    Returns:
        URI del modelo registrado (``models:/...``).
    """
    example = X_example.head(5)
    signature = infer_signature(example, inference_pipeline.predict_proba(example))
    info = mlflow.sklearn.log_model(
        sk_model=inference_pipeline,
        name=name,
        signature=signature,
        input_example=example,
        pip_requirements=pip_requirements,
        pyfunc_predict_fn="predict_proba",
        metadata=metadata,
        skops_trusted_types=_skops_trusted_types(inference_pipeline),
    )
    return info.model_uri


def log_source_code(src_dir: Path, artifact_path: str = "code/src") -> int:
    """Registra los ``.py`` de ``src_dir`` en el run activo (sin ``__pycache__``). Devuelve cuántos."""
    files = sorted(Path(src_dir).glob("*.py"))
    for path in files:
        mlflow.log_artifact(str(path), artifact_path)
    return len(files)


def _list_artifacts_recursive(client: MlflowClient, run_id: str, path: str | None = None) -> list[str]:
    files: list[str] = []
    for item in client.list_artifacts(run_id, path):
        if item.is_dir:
            files.extend(_list_artifacts_recursive(client, run_id, item.path))
        else:
            files.append(item.path)
    return files


def audit_experiment(
    experiment_name: str,
    expected_artifacts: list[str],
    order_by: str = "metrics.val_pr_auc DESC",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla comparativa de runs (``mlflow.search_runs``) y verificación de artefactos por run.

    Args:
        experiment_name: experimento a auditar.
        expected_artifacts: rutas de artefacto que todo run de modelo debe tener.
        order_by: orden de la tabla comparativa.

    Returns:
        ``(runs, artifacts)``: métricas clave por run y una matriz run x artefacto esperado.
    """
    runs = mlflow.search_runs(experiment_names=[experiment_name], order_by=[order_by])
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    logged_models = mlflow.search_logged_models(experiment_ids=[experiment.experiment_id], output_format="list")
    runs_with_model = {model.source_run_id for model in logged_models}

    audit_rows = []
    for _, run in runs.iterrows():
        files = set(_list_artifacts_recursive(client, run["run_id"]))
        row: dict[str, Any] = {"run": run.get("tags.mlflow.runName"), "stage": run.get("tags.stage")}
        if run.get("tags.stage") == "robustness":
            row.update({artifact: "n/a" for artifact in expected_artifacts})
            row["mlflow_model"] = "n/a"
        else:
            onnx_skipped = run.get("tags.onnx_export") == "skipped"
            for artifact in expected_artifacts:
                if artifact.endswith(".onnx") and onnx_skipped:
                    row[artifact] = "n/a"
                else:
                    row[artifact] = "OK" if artifact in files else col("missing")
            row["mlflow_model"] = "OK" if run["run_id"] in runs_with_model else col("missing")
        row[col("n_artifacts")] = len(files)
        audit_rows.append(row)
    artifacts = pd.DataFrame(audit_rows).set_index("run")

    metric_cols = [
        "tags.mlflow.runName",
        "tags.stage",
        "tags.balancing",
        "params.score_type",
        "params.threshold",
        "params.threshold_probability",
        "metrics.val_proba_saturated_rows",
        "metrics.val_pr_auc",
        "metrics.test_pr_auc",
        "metrics.test_roc_auc",
        "metrics.test_f1",
        "metrics.test_precision",
        "metrics.test_recall",
        "metrics.test_specificity",
        "metrics.test_mcc",
        "metrics.fit_seconds",
        "tags.hw.lightgbm_device",
        "tags.data.version",
    ]
    present = [c for c in metric_cols if c in runs.columns]
    table = runs[present].rename(columns=lambda c: c.split(".", 1)[1] if "." in c else c)
    return table, artifacts
