"""Registro escalable de modelos y construcción de pipelines de entrenamiento e inferencia.

Agregar un modelo es una llamada a :func:`register_model` con un ``ModelSpec``:
el bucle de entrenamiento, MLflow, la exportación y SHAP lo toman sin cambios.

El balanceo (SMOTE, submuestreo) vive dentro de un ``imblearn.pipeline.Pipeline``:
``imblearn`` solo aplica los *samplers* durante ``fit``; en ``predict`` y
``predict_proba`` se saltan. Así el balanceo nunca toca ``val`` ni ``test``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from imblearn.base import SamplerMixin
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .hardware import HardwareInfo, device_params
from .i18n import tr

Balancing = Literal["none", "class_weight", "smote", "undersample"]
ExplainerKind = Literal["tree", "linear", "none"]
EstimatorFactory = Callable[[dict[str, Any], int], ClassifierMixin]


@dataclass(frozen=True)
class ModelSpec:
    """Especificación declarativa de un modelo del registro.

    Attributes:
        name: identificador único (nombre del run en MLflow y de la carpeta en ``models/``).
        family: ``"sklearn"`` o ``"lightgbm"``; decide los parámetros de dispositivo.
        factory: función ``(device_params, random_state) -> estimador`` sin ajustar.
        balancing: estrategia contra el desbalance.
        sampler_params: parámetros del *sampler* si ``balancing`` es ``smote`` o ``undersample``.
        explainer: tipo de explicador SHAP compatible.
        export_onnx: si se exporta a ONNX.
        is_baseline: marca las líneas base (no compiten en la selección del mejor modelo).
        description: texto corto para el reporte.
        description_en: el mismo texto en inglés (si falta, se usa ``description``).
    """

    name: str
    family: Literal["sklearn", "lightgbm"]
    factory: EstimatorFactory
    balancing: Balancing = "none"
    sampler_params: dict[str, Any] = field(default_factory=dict)
    explainer: ExplainerKind = "tree"
    export_onnx: bool = True
    is_baseline: bool = False
    description: str = ""
    description_en: str = ""

    def describe(self) -> str:
        """Descripción en el idioma activo (ver ``src.i18n``)."""
        return tr(self.description, self.description_en or self.description)


MODEL_REGISTRY: dict[str, ModelSpec] = {}


def register_model(spec: ModelSpec, overwrite: bool = False) -> ModelSpec:
    """Agrega un modelo al registro global.

    Raises:
        ValueError: si el nombre ya existe y ``overwrite`` es ``False``.
    """
    if spec.name in MODEL_REGISTRY and not overwrite:
        raise ValueError(tr(f"El modelo '{spec.name}' ya está registrado", f"Model '{spec.name}' is already registered"))
    MODEL_REGISTRY[spec.name] = spec
    return spec


def get_model_specs(names: list[str] | None = None) -> list[ModelSpec]:
    """Devuelve las especificaciones pedidas (todas, en orden de registro, si ``names`` es ``None``)."""
    if names is None:
        return list(MODEL_REGISTRY.values())
    missing = [name for name in names if name not in MODEL_REGISTRY]
    if missing:
        raise KeyError(tr(f"Modelos no registrados: {missing}", f"Unregistered models: {missing}"))
    return [MODEL_REGISTRY[name] for name in names]


def build_sampler(spec: ModelSpec, random_state: int) -> SMOTE | RandomUnderSampler | None:
    """Crea el *sampler* del ``ModelSpec`` o ``None`` si el balanceo no requiere remuestreo."""
    if spec.balancing == "smote":
        return SMOTE(random_state=random_state, **spec.sampler_params)
    if spec.balancing == "undersample":
        return RandomUnderSampler(random_state=random_state, **spec.sampler_params)
    return None


def build_training_pipeline(
    spec: ModelSpec,
    preprocessor: ColumnTransformer,
    hardware: HardwareInfo,
    random_state: int,
) -> ImbPipeline:
    """Pipeline de entrenamiento: ``preprocessor -> [sampler] -> model``.

    El preprocesador se clona para que cada modelo se ajuste desde cero.
    """
    steps: list[tuple[str, Any]] = [("preprocessor", clone(preprocessor))]
    sampler = build_sampler(spec, random_state)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", spec.factory(device_params(spec.family, hardware), random_state)))
    return ImbPipeline(steps)


def to_inference_pipeline(training_pipeline: ImbPipeline) -> Pipeline:
    """Pipeline de inferencia de scikit-learn con los pasos ya ajustados y sin *samplers*.

    Es el que se exporta a ONNX, joblib y MLflow: en producción no se remuestrea.
    """
    steps = [(name, step) for name, step in training_pipeline.steps if not isinstance(step, SamplerMixin)]
    return Pipeline(steps)


def _register_defaults() -> None:
    """Registra la línea base trivial y los cuatro modelos pedidos."""
    register_model(
        ModelSpec(
            name="dummy_prior",
            family="sklearn",
            factory=lambda device, seed: DummyClassifier(strategy="prior"),
            explainer="none",
            export_onnx=False,
            is_baseline=True,
            description="Piso de referencia: puntúa a todos con la prevalencia (PR-AUC = tasa de fraude).",
            description_en="Reference floor: scores every transaction with the prevalence (PR-AUC = fraud rate).",
        )
    )
    register_model(
        ModelSpec(
            name="logistic_regression",
            family="sklearn",
            factory=lambda device, seed: LogisticRegression(
                class_weight="balanced", C=1.0, max_iter=2000, random_state=seed
            ),
            balancing="class_weight",
            explainer="linear",
            description="Línea base del laboratorio para tabular: lineal, rápida e interpretable.",
            description_en="Lab baseline for tabular data: linear, fast and interpretable.",
        )
    )
    register_model(
        ModelSpec(
            name="decision_tree",
            family="sklearn",
            factory=lambda device, seed: DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=20, random_state=seed
            ),
            balancing="undersample",
            sampler_params={"sampling_strategy": 0.1},
            description="Árbol poco profundo con submuestreo aleatorio de la clase mayoritaria (1:10).",
            description_en="Shallow tree with random undersampling of the majority class (1:10).",
        )
    )
    register_model(
        ModelSpec(
            name="random_forest",
            family="sklearn",
            factory=lambda device, seed: RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=5,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
            balancing="class_weight",
            description="Bosque con pesos por clase recalculados en cada muestra bootstrap.",
            description_en="Forest with class weights recomputed on each bootstrap sample.",
        )
    )
    register_model(
        ModelSpec(
            name="lightgbm",
            family="lightgbm",
            factory=lambda device, seed: LGBMClassifier(
                n_estimators=400,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=seed,
                n_jobs=-1,
                deterministic=True,  # resultados estables en CPU con los mismos datos e hilos
                force_col_wise=True,
                verbose=-1,
                **device,
            ),
            balancing="smote",
            sampler_params={"sampling_strategy": 0.1, "k_neighbors": 5},
            description="Gradient boosting con SMOTE (1:10) aplicado solo al ajustar.",
            description_en="Gradient boosting with SMOTE (1:10) applied only at fit time.",
        )
    )


_register_defaults()
