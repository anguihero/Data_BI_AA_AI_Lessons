"""Orquestación: entrenar cada modelo del registro, evaluarlo, exportarlo y registrarlo en MLflow.

Flujo por modelo (un run de MLflow):

1. Ajuste del pipeline ``preprocessor -> [sampler] -> model`` solo con ``train``.
2. Pruebas de fuga del pipeline ajustado.
3. Umbral elegido en ``val``; métricas y matrices de confusión en ``train`` y ``val``.
4. Exportación: joblib, ONNX (validado con onnxruntime), modelo nativo de MLflow
   y ``decision_threshold.json`` con la regla de decisión.

Puntuación de ranking frente a probabilidad: si el modelo tiene ``decision_function``
(regresión logística; LightGBM desde 4.7, con el margen en log-odds) se ordena por
el logit, porque ``predict_proba`` puede saturar en 1.0 en ``float64`` y crear
empates artificiales que bajan la PR-AUC. La probabilidad
se usa para Brier, calibración y para expresar el umbral en la escala que entrega
el modelo exportado (``threshold_probability``).

``test`` se evalúa después, con :func:`evaluate_on_test`, cuando la selección del
mejor modelo ya quedó fijada con ``val``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from .config import ExperimentConfig, ProjectPaths
from .data import DatasetInfo, split_summary, temporal_split
from .evaluation import (
    best_threshold,
    bootstrap_pr_auc_samples,
    classification_metrics,
    confusion_counts,
    paired_bootstrap_difference,
    plot_confusion_matrix,
)
from .export import export_onnx, save_joblib, validate_onnx
from .features import FLAG_AND_CYCLIC_FEATURES, MODEL_FEATURES, split_xy
from .hardware import HardwareInfo
from .i18n import col, tr
from .leakage import check_inference_pipeline, check_preprocessor_fitted_on_train
from .logging_utils import get_logger
from .mlflow_utils import flatten_params, log_inference_model, log_source_code, log_split_metrics
from .models import ModelSpec, build_training_pipeline, to_inference_pipeline
from .preprocessing import build_preprocessor
from .utils import save_json

logger = get_logger("training")


@dataclass
class ExperimentResult:
    """Todo lo que produce un modelo del registro: pipeline, puntuaciones, métricas y rutas.

    ``scores`` es la puntuación de ranking (logit o probabilidad, según ``score_type``)
    y ``threshold`` está en esa escala; ``probas`` y ``threshold_probability`` son su
    equivalente en probabilidad.
    """

    spec: ModelSpec
    run_id: str
    pipeline: ImbPipeline
    inference_pipeline: Pipeline
    threshold: float
    threshold_probability: float
    score_type: str
    fit_seconds: float
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    probas: dict[str, np.ndarray] = field(default_factory=dict)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)
    onnx_validation: dict[str, float | bool] | None = None
    model_uri: str | None = None

    @property
    def name(self) -> str:
        return self.spec.name


def score_pipeline(pipeline: Pipeline | ImbPipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, str]:
    """Puntuación de ranking, probabilidad de fraude y tipo de puntuación.

    Returns:
        ``(score, proba, score_type)``: ``score`` es el logit (``decision_function``)
        cuando el modelo lo ofrece y la probabilidad en otro caso; ``score_type`` es
        ``"logit"`` o ``"probability"``.
    """
    proba = pipeline.predict_proba(X)[:, 1]
    if hasattr(pipeline, "decision_function"):
        return np.asarray(pipeline.decision_function(X), dtype=float), proba, "logit"
    return proba, proba, "probability"


def threshold_to_probability(threshold: float, score_type: str) -> float:
    """Expresa el umbral en escala de probabilidad (``expit`` si la puntuación es un logit)."""
    return float(expit(threshold)) if score_type == "logit" else float(threshold)


def saturated_rows(proba: np.ndarray) -> int:
    """Filas con probabilidad exactamente 0 o 1 en ``float64``: empates que la probabilidad no puede ordenar."""
    proba = np.asarray(proba)
    return int(np.sum((proba == 0.0) | (proba == 1.0)))


def experiment_tags(
    hardware: HardwareInfo,
    dataset: DatasetInfo,
    config: ExperimentConfig,
    versions: dict[str, str],
    commit: str | None,
    split_strategy: str = "stratified_group",
    code_sha256: str | None = None,
    git_dirty: bool | None = None,
) -> dict[str, str]:
    """Etiquetas comunes de entorno, datos, código y diseño para todos los runs."""
    tags = {
        **hardware.as_tags(),
        "data.source": dataset.source,
        "data.version": dataset.version,
        "data.content_sha256": dataset.content_sha256,
        "data.file_sha256": dataset.file_sha256 or "n/a",
        "split_strategy": split_strategy,
        "random_state": str(config.random_state),
        "threshold_strategy": config.threshold_strategy,
        "git_commit": commit or "n/a",
        "git_dirty": "n/a" if git_dirty is None else str(git_dirty),
        "code.src_sha256": code_sha256 or "n/a",
    }
    tags.update({f"lib.{name}": version for name, version in versions.items()})
    return tags


def _model_params(pipeline: ImbPipeline) -> dict[str, Any]:
    params = {f"model.{k}": v for k, v in pipeline.named_steps["model"].get_params().items()}
    if "sampler" in pipeline.named_steps:
        sampler = pipeline.named_steps["sampler"]
        params["sampler.class"] = type(sampler).__name__
        params.update({f"sampler.{k}": v for k, v in sampler.get_params().items()})
    return params


def format_probability(probability: float) -> str:
    """Probabilidad legible: tres decimales, notación científica cerca de 0 y ``1 - x`` cerca de 1."""
    if probability > 0.999:
        return "1" if probability >= 1.0 else f"1 - {1 - probability:.1e}"
    if 0.0 < probability < 0.001:
        return f"{probability:.1e}"
    return f"{probability:.3f}"


def _log_confusion(counts: dict[str, int], split: str, model_name: str, threshold_probability: float) -> None:
    mlflow.log_dict(counts, f"confusion_matrix/{split}.json")
    label = tr("umbral p", "threshold p")
    fig = plot_confusion_matrix(counts, f"{model_name} | {split} | {label} = {format_probability(threshold_probability)}")
    mlflow.log_figure(fig, f"confusion_matrix/{split}.png")
    plt.close(fig)


def run_experiment(
    spec: ModelSpec,
    preprocessor: ColumnTransformer,
    X: dict[str, pd.DataFrame],
    y: dict[str, pd.Series],
    hardware: HardwareInfo,
    config: ExperimentConfig,
    paths: ProjectPaths,
    base_tags: dict[str, str],
    pip_requirements: list[str],
) -> ExperimentResult:
    """Entrena, evalúa en ``train``/``val``, exporta y registra un modelo en su propio run de MLflow.

    Args:
        spec: modelo del registro.
        preprocessor: ``ColumnTransformer`` sin ajustar (se clona).
        X, y: particiones ``train`` y ``val`` (``test`` no se usa aquí).
        hardware: dispositivo detectado.
        config: configuración del experimento.
        paths: rutas del proyecto (``models/``).
        base_tags: etiquetas comunes (entorno y datos).
        pip_requirements: dependencias fijadas del modelo MLflow.
    """
    with mlflow.start_run(run_name=spec.name) as run:
        mlflow.set_tags(
            {
                **base_tags,
                "model_name": spec.name,
                "model_family": spec.family,
                "balancing": spec.balancing,
                "is_baseline": str(spec.is_baseline),
                "stage": "train_val",
                "mlflow.note.content": spec.describe(),
            }
        )
        pipeline = build_training_pipeline(spec, preprocessor, hardware, config.random_state)
        start = time.perf_counter()
        pipeline.fit(X["train"], y["train"])
        fit_seconds = time.perf_counter() - start
        logger.info(tr("%s ajustado en %.1f s", "%s fitted in %.1f s"), spec.name, fit_seconds)

        inference = to_inference_pipeline(pipeline)
        leakage = {
            "preprocessor_fitted_on_train": check_preprocessor_fitted_on_train(pipeline, X["train"]),
            "inference_pipeline": check_inference_pipeline(pipeline, inference, X["val"]),
        }
        mlflow.log_dict(leakage, "checks/leakage.json")

        scores: dict[str, np.ndarray] = {}
        probas: dict[str, np.ndarray] = {}
        score_type = "probability"
        for split in ("train", "val"):
            scores[split], probas[split], score_type = score_pipeline(pipeline, X[split])
        threshold = best_threshold(y["val"].to_numpy(), scores["val"], config.threshold_strategy, config.target_recall)
        threshold_probability = threshold_to_probability(threshold, score_type)
        metrics = {
            split: classification_metrics(y[split].to_numpy(), scores[split], threshold, config.target_recall, y_proba=probas[split])
            for split in scores
        }
        confusion = {split: confusion_counts(y[split].to_numpy(), (scores[split] >= threshold).astype(int)) for split in scores}
        # La regla publicada (probabilidad >= threshold_probability) debe dar las mismas decisiones que la evaluada.
        rule_agreement = float(np.mean((probas["val"] >= threshold_probability) == (scores["val"] >= threshold)))

        mlflow.log_params(
            flatten_params(
                {
                    "balancing": spec.balancing,
                    "score_type": score_type,
                    "threshold": repr(float(threshold)),
                    "threshold_probability": repr(threshold_probability),
                    "threshold_strategy": config.threshold_strategy,
                    "target_recall": config.target_recall,
                    "n_features": X["train"].shape[1],
                    "n_train": len(X["train"]),
                    "n_val": len(X["val"]),
                    **_model_params(pipeline),
                }
            )
        )
        mlflow.log_dict({"features": list(X["train"].columns)}, "features/feature_names.json")
        mlflow.log_metrics({"fit_seconds": fit_seconds, "threshold_rule_agreement_val": rule_agreement})
        for split in scores:
            log_split_metrics(metrics[split], split)
            mlflow.log_metric(f"{split}_proba_saturated_rows", saturated_rows(probas[split]))
            _log_confusion(confusion[split], split, spec.name, threshold_probability)
        log_source_code(Path(__file__).resolve().parent)  # el código que realmente se ejecutó

        model_dir = paths.models_dir / spec.name
        threshold_info = {
            "model": spec.name,
            "score_type": score_type,
            "threshold_score": float(threshold),
            "threshold_probability": threshold_probability,
            "strategy": config.threshold_strategy,
            "chosen_on": "val",
            "rule": tr("fraude si probabilities[:, 1] >= threshold_probability", "fraud if probabilities[:, 1] >= threshold_probability"),
            "rule_agreement_val": rule_agreement,
            "note": tr(
                "predict() de scikit-learn y la salida 'label' de ONNX usan 0.5; aplicar este umbral sobre "
                "las probabilidades. Si score_type es 'logit', el orden exacto lo da decision_function "
                "(joblib): en float32 (ONNX) las probabilidades muy cercanas a 1 pueden empatar.",
                "scikit-learn predict() and the ONNX 'label' output use 0.5; apply this threshold to the "
                "probabilities. If score_type is 'logit', decision_function (joblib) gives the exact ranking: "
                "in float32 (ONNX) probabilities very close to 1 can tie.",
            ),
        }
        artifacts = {
            "joblib": save_joblib(inference, model_dir / "model.joblib"),
            "threshold": save_json(threshold_info, model_dir / "decision_threshold.json"),
        }
        mlflow.log_artifact(str(artifacts["joblib"]), "model_files")
        mlflow.log_artifact(str(artifacts["threshold"]), "model_files")

        onnx_validation = None
        if spec.export_onnx:
            artifacts["onnx"] = export_onnx(inference, list(X["train"].columns), model_dir / "model.onnx")
            onnx_validation = validate_onnx(artifacts["onnx"], inference, X["val"], threshold_probability, config.onnx_atol)
            mlflow.log_artifact(str(artifacts["onnx"]), "model_files")
            mlflow.log_dict(onnx_validation, "model_files/onnx_validation.json")
            mlflow.log_metrics(
                {
                    "onnx_max_abs_diff": float(onnx_validation["max_abs_diff"]),
                    "onnx_decision_agreement": float(onnx_validation["decision_agreement"]),
                    "onnx_latency_ms_per_1k": float(onnx_validation["latency_ms_per_1k_rows"]),
                }
            )
            mlflow.set_tag("onnx_export", "ok" if onnx_validation["passed"] else "differences")
        else:
            mlflow.set_tag("onnx_export", "skipped")

        model_uri = log_inference_model(inference, X["train"], pip_requirements, metadata=threshold_info)
        logger.info(
            tr("%s | val PR-AUC=%.4f | puntuación=%s | umbral=%.6g (p=%s) | run %s", "%s | val PR-AUC=%.4f | score=%s | threshold=%.6g (p=%s) | run %s"),
            spec.name,
            metrics["val"]["pr_auc"],
            score_type,
            threshold,
            format_probability(threshold_probability),
            run.info.run_id,
        )

    return ExperimentResult(
        spec=spec,
        run_id=run.info.run_id,
        pipeline=pipeline,
        inference_pipeline=inference,
        threshold=threshold,
        threshold_probability=threshold_probability,
        score_type=score_type,
        fit_seconds=fit_seconds,
        scores=scores,
        probas=probas,
        metrics=metrics,
        confusion=confusion,
        artifacts=artifacts,
        onnx_validation=onnx_validation,
        model_uri=model_uri,
    )


def select_best(results: dict[str, ExperimentResult], metric: str = "pr_auc", split: str = "val") -> ExperimentResult:
    """Mejor modelo por ``metric`` en ``split`` (``val``); las líneas base triviales no compiten."""
    candidates = [r for r in results.values() if not r.spec.is_baseline]
    if not candidates:
        raise ValueError(tr("No hay modelos candidatos", "No candidate models"))
    if split == "test":
        raise ValueError(tr("La selección no puede usar test", "Model selection cannot use test"))
    return max(candidates, key=lambda r: r.metrics[split][metric])


def evaluate_on_test(result: ExperimentResult, X_test: pd.DataFrame, y_test: pd.Series, config: ExperimentConfig) -> dict[str, float]:
    """Evalúa en ``test`` con el umbral de ``val`` y agrega las métricas al run existente."""
    scores, probas, _ = score_pipeline(result.pipeline, X_test)
    metrics = classification_metrics(y_test.to_numpy(), scores, result.threshold, config.target_recall, y_proba=probas)
    counts = confusion_counts(y_test.to_numpy(), (scores >= result.threshold).astype(int))
    with mlflow.start_run(run_id=result.run_id):
        log_split_metrics(metrics, "test")
        mlflow.log_metric("test_proba_saturated_rows", saturated_rows(probas))
        _log_confusion(counts, "test", result.name, result.threshold_probability)
        mlflow.set_tag("stage", "final_test")
    result.scores["test"] = scores
    result.probas["test"] = probas
    result.metrics["test"] = metrics
    result.confusion["test"] = counts
    return metrics


def metrics_frame(results: dict[str, ExperimentResult], split: str, metrics: tuple[str, ...]) -> pd.DataFrame:
    """Tabla modelo x métrica para una partición."""
    rows = {name: {m: r.metrics[split][m] for m in metrics} for name, r in results.items() if split in r.metrics}
    return pd.DataFrame(rows).T


def run_temporal_check(
    spec: ModelSpec,
    preprocessor: ColumnTransformer,
    frame: pd.DataFrame,
    hardware: HardwareInfo,
    config: ExperimentConfig,
    base_tags: dict[str, str],
) -> dict[str, Any]:
    """Re-entrena ``spec`` con una partición temporal (pasado -> futuro) y mide la PR-AUC con IC.

    Es un chequeo de robustez del diseño, no reemplaza la evaluación principal:
    responde si la partición aleatoria estratificada sobreestima el desempeño.

    Returns:
        Diccionario con ``run_id``, resumen de particiones, métricas, IC de la
        PR-AUC en ``test``, umbral y ``pr_auc_boot`` (la distribución bootstrap,
        para comparar con la de la partición principal).
    """
    splits = temporal_split(frame, "Time", config.train_size, config.val_size)
    X = {}
    y = {}
    for name, part in splits.items():
        X[name], y[name] = split_xy(part, MODEL_FEATURES)
    with mlflow.start_run(run_name=f"{spec.name}__temporal_check") as run:
        mlflow.set_tags({**base_tags, "split_strategy": "temporal", "stage": "robustness", "model_name": spec.name, "balancing": spec.balancing})
        pipeline = build_training_pipeline(spec, preprocessor, hardware, config.random_state)
        pipeline.fit(X["train"], y["train"])
        scores: dict[str, np.ndarray] = {}
        probas: dict[str, np.ndarray] = {}
        score_type = "probability"
        for name in ("val", "test"):
            scores[name], probas[name], score_type = score_pipeline(pipeline, X[name])
        threshold = best_threshold(y["val"].to_numpy(), scores["val"], config.threshold_strategy, config.target_recall)
        metrics = {
            name: classification_metrics(y[name].to_numpy(), scores[name], threshold, config.target_recall, y_proba=probas[name])
            for name in scores
        }
        boot = bootstrap_pr_auc_samples(y["test"].to_numpy(), scores["test"], config.n_bootstrap, config.random_state)
        alpha = (1 - config.ci_level) / 2
        ci = {
            "pr_auc": metrics["test"]["pr_auc"],
            col("ci_low"): float(np.quantile(boot, alpha)),
            col("ci_high"): float(np.quantile(boot, 1 - alpha)),
        }
        mlflow.log_params(
            {
                "score_type": score_type,
                "threshold": repr(float(threshold)),
                "time_cut_train_end": float(splits["train"]["Time"].max()),
                "time_cut_val_end": float(splits["val"]["Time"].max()),
            }
        )
        for name in metrics:
            log_split_metrics(metrics[name], name)
        mlflow.log_metrics({"test_pr_auc_ci_low": ci[col("ci_low")], "test_pr_auc_ci_high": ci[col("ci_high")]})
    summary = split_summary(splits)
    summary[col("from_hour")] = [part["Time"].min() / 3600 for part in splits.values()]
    summary[col("to_hour")] = [part["Time"].max() / 3600 for part in splits.values()]
    return {"run_id": run.info.run_id, "splits": summary, "metrics": metrics, "ci": ci, "threshold": threshold, "pr_auc_boot": boot}


def feature_ablation(
    spec: ModelSpec,
    drop: list[str],
    splits: dict[str, pd.DataFrame],
    frame: pd.DataFrame,
    hardware: HardwareInfo,
    config: ExperimentConfig,
) -> pd.DataFrame:
    """Re-entrena ``spec`` sin las variables ``drop`` y compara la PR-AUC con el modelo completo.

    Es un diagnóstico, no una selección: evalúa en ``val`` de la partición principal
    y en ``val``/``test`` de la partición temporal, nunca en el ``test`` principal.
    Responde si unas variables generalizan hacia adelante en el tiempo o solo
    ayudan dentro de la partición aleatoria (por ejemplo, memorizando ráfagas).

    Args:
        spec: modelo a re-entrenar (el seleccionado).
        drop: variables que se quitan.
        splits: partición principal con las variables ya calculadas (``add_features``).
        frame: todas las filas con variables calculadas, para la partición temporal.

    Returns:
        Una fila por diseño con la PR-AUC de ambas variantes y la diferencia pareada
        (completo - sin) con su IC bootstrap.
    """
    kept = [f for f in MODEL_FEATURES if f not in drop]
    variants = {
        "completo": (MODEL_FEATURES, build_preprocessor()),
        "sin": (kept, build_preprocessor(passthrough_features=[f for f in FLAG_AND_CYCLIC_FEATURES if f not in drop])),
    }
    random_design = tr("aleatoria por grupos", "group-aware random")
    designs = {
        random_design: splits,
        "temporal": temporal_split(frame, "Time", config.train_size, config.val_size),
    }
    evaluations = [(random_design, "val"), ("temporal", "val"), ("temporal", "test")]
    pipelines: dict[tuple[str, str], ImbPipeline] = {}
    for design, parts in designs.items():
        for variant, (features, preprocessor) in variants.items():
            X_train, y_train = split_xy(parts["train"], features)
            pipelines[(design, variant)] = build_training_pipeline(spec, preprocessor, hardware, config.random_state).fit(X_train, y_train)
    rows = []
    for design, split in evaluations:
        part = designs[design][split]
        y_eval = part["Class"].to_numpy()
        scores = {}
        for variant, (features, _) in variants.items():
            X_eval, _ = split_xy(part, features)
            scores[variant], _, _ = score_pipeline(pipelines[(design, variant)], X_eval)
        diff = paired_bootstrap_difference(y_eval, scores["completo"], scores["sin"], config.n_bootstrap, config.ci_level, config.random_state)
        rows.append(
            {
                col("evaluation"): f"{design}: {split}",
                col("frauds"): int(y_eval.sum()),
                col("pr_auc_full"): float(average_precision_score(y_eval, scores["completo"])),
                col("pr_auc_without"): float(average_precision_score(y_eval, scores["sin"])),
                **diff,
            }
        )
    logger.info(tr("Ablación de %s sin %s completada", "Ablation of %s without %s completed"), spec.name, drop)
    return pd.DataFrame(rows).set_index(col("evaluation"))
