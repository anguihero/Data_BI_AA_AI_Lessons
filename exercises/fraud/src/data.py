"""Carga, versionado, limpieza de duplicados y partición de los datos.

Dataset de referencia: *Credit Card Fraud Detection* (ULB Machine Learning Group,
Kaggle). Si el CSV no está disponible se puede generar un dataset sintético
desbalanceado con el mismo esquema, útil solo para pruebas de humo del código.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from .config import TARGET
from .i18n import col, tr
from .logging_utils import get_logger
from .utils import file_sha256, save_json

logger = get_logger("data")

PCA_COLUMNS: list[str] = [f"V{i}" for i in range(1, 29)]
RAW_COLUMNS: list[str] = ["Time", *PCA_COLUMNS, "Amount", TARGET]
SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")


@dataclass(frozen=True)
class DatasetInfo:
    """Metadatos que identifican la versión exacta de los datos usados."""

    source: str
    path: str | None
    file_sha256: str | None
    content_sha256: str
    n_rows: int
    n_columns: int
    n_frauds: int
    fraud_rate: float

    @property
    def version(self) -> str:
        """Identificador corto de la versión de datos (primeros 12 caracteres del hash del contenido)."""
        return self.content_sha256[:12]

    def as_dict(self) -> dict[str, object]:
        """Diccionario serializable (para JSON o MLflow)."""
        return {**asdict(self), "version": self.version}


def dataframe_sha256(df: pd.DataFrame) -> str:
    """Hash SHA-256 del contenido de un DataFrame (independiente del índice)."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    digest = hashlib.sha256(row_hashes.tobytes())
    digest.update(",".join(map(str, df.columns)).encode("utf-8"))
    return digest.hexdigest()


def make_synthetic_creditcard(
    n_samples: int = 100_000,
    fraud_rate: float = 0.00173,
    random_state: int = 42,
) -> pd.DataFrame:
    """Genera un dataset sintético desbalanceado con el esquema de ``creditcard.csv``.

    Solo sirve para probar que el código corre de punta a punta. Sus métricas no
    dicen nada del problema real: las relaciones se fabrican con ``make_classification``.

    Args:
        n_samples: número de transacciones.
        fraud_rate: proporción de la clase positiva (0,173 % en el dataset original).
        random_state: semilla.
    """
    rng = np.random.default_rng(random_state)
    features, target = make_classification(
        n_samples=n_samples,
        n_features=len(PCA_COLUMNS),
        n_informative=8,
        n_redundant=4,
        n_clusters_per_class=2,
        weights=[1.0 - fraud_rate],
        flip_y=0.0,
        class_sep=1.2,
        random_state=random_state,
    )
    df = pd.DataFrame(features, columns=PCA_COLUMNS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_792, size=n_samples)).round(0))
    legit_amount = rng.lognormal(mean=3.1, sigma=1.3, size=n_samples)
    fraud_amount = rng.lognormal(mean=2.4, sigma=1.9, size=n_samples)
    df["Amount"] = np.where(target == 1, fraud_amount, legit_amount).round(2)
    df[TARGET] = target.astype("int64")
    logger.info(tr("Dataset sintético generado: %d filas, %d fraudes", "Synthetic dataset generated: %d rows, %d frauds"), len(df), int(target.sum()))
    return df[RAW_COLUMNS]


def load_creditcard(
    path: Path,
    source: str = "auto",
    synthetic_n_samples: int = 100_000,
    synthetic_fraud_rate: float = 0.00173,
    random_state: int = 42,
) -> tuple[pd.DataFrame, DatasetInfo]:
    """Carga ``creditcard.csv`` o, si no existe y se permite, genera el dataset sintético.

    Args:
        path: ruta configurable del CSV (ver ``ProjectPaths`` y ``FRAUD_DATA_PATH``).
        source: ``auto`` (CSV si existe, si no sintético), ``kaggle`` (exige el CSV) o ``synthetic``.
        synthetic_n_samples: filas del dataset sintético.
        synthetic_fraud_rate: tasa de fraude del dataset sintético.
        random_state: semilla del generador sintético.

    Returns:
        El DataFrame y sus metadatos de versión.
    """
    path = Path(path)
    use_csv = source == "kaggle" or (source == "auto" and path.exists())
    if use_csv:
        if not path.exists():
            raise FileNotFoundError(tr(
                f"No se encontró {path}. Descárgalo de "
                "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud o usa FRAUD_DATA_SOURCE=synthetic.",
                f"{path} not found. Download it from "
                "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud or set FRAUD_DATA_SOURCE=synthetic.",
            ))
        df = pd.read_csv(path)
        missing = sorted(set(RAW_COLUMNS) - set(df.columns))
        if missing:
            raise ValueError(tr(f"Al CSV le faltan columnas esperadas: {missing}", f"The CSV is missing expected columns: {missing}"))
        df = df[RAW_COLUMNS]
        data_source, file_hash = "kaggle_creditcard", file_sha256(path)
        logger.info(tr("CSV cargado desde %s", "CSV loaded from %s"), path)
    else:
        if source == "auto":
            logger.warning(tr("No existe %s: se usa un dataset SINTÉTICO (solo para pruebas)", "%s does not exist: using a SYNTHETIC dataset (testing only)"), path)
        df = make_synthetic_creditcard(synthetic_n_samples, synthetic_fraud_rate, random_state)
        data_source, file_hash = "synthetic", None

    info = DatasetInfo(
        source=data_source,
        path=str(path) if use_csv else None,
        file_sha256=file_hash,
        content_sha256=dataframe_sha256(df),
        n_rows=len(df),
        n_columns=df.shape[1],
        n_frauds=int(df[TARGET].sum()),
        fraud_rate=float(df[TARGET].mean()),
    )
    logger.info(
        tr("Datos: %s | %d filas | %d fraudes (%.4f %%) | versión %s", "Data: %s | %d rows | %d frauds (%.4f %%) | version %s"),
        info.source,
        info.n_rows,
        info.n_frauds,
        100 * info.fraud_rate,
        info.version,
    )
    return df, info


def drop_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Elimina filas idénticas (incluida la etiqueta) antes de partir.

    Si una fila duplicada cae en ``train`` y su copia en ``test``, el modelo se
    evalúa sobre algo que ya vio: es fuga por duplicados.

    Returns:
        El DataFrame sin duplicados (índice reiniciado) y un resumen de lo eliminado.
    """
    duplicated = df.duplicated(keep="first")
    feature_cols = [c for c in df.columns if c != TARGET]
    conflicting = df[df.duplicated(subset=feature_cols, keep=False)].groupby(feature_cols)[TARGET].nunique()
    summary = {
        "rows_before": len(df),
        "duplicates_removed": int(duplicated.sum()),
        "fraud_duplicates_removed": int(df.loc[duplicated, TARGET].sum()),
        "feature_groups_with_conflicting_labels": int((conflicting > 1).sum()),
    }
    clean = df.loc[~duplicated].reset_index(drop=True)
    summary["rows_after"] = len(clean)
    logger.info(
        tr("Duplicados exactos eliminados: %d (de ellos %d fraudes). Filas: %d -> %d", "Exact duplicates removed: %d (%d of them frauds). Rows: %d -> %d"),
        summary["duplicates_removed"],
        summary["fraud_duplicates_removed"],
        summary["rows_before"],
        summary["rows_after"],
    )
    return clean, summary


GROUP_KEY_COLUMNS: list[str] = [*PCA_COLUMNS, "Amount"]


def group_key(df: pd.DataFrame, columns: list[str] | None = None) -> pd.Series:
    """Identificador de grupo: hash de las columnas dadas (por defecto ``V1``-``V28`` y ``Amount``).

    Filas con las mismas variables y distinto ``Time`` son casi duplicados: el mismo
    cargo repetido (probablemente la misma tarjeta y comercio). Deben caer en la misma
    partición; si no, el modelo se evalúa sobre "gemelos" de filas que ya vio.
    """
    return pd.util.hash_pandas_object(df[columns or GROUP_KEY_COLUMNS], index=False).rename("group_id")


def group_summary(df: pd.DataFrame, groups: pd.Series, target: str = TARGET) -> dict[str, int]:
    """Cuántos grupos tienen más de una fila y cuántas filas y fraudes involucran."""
    sizes = groups.map(groups.value_counts())
    multi = sizes > 1
    return {
        col("groups"): int(groups.nunique()),
        col("multi_row_groups"): int(groups[multi].nunique()),
        col("rows_in_repeated_groups"): int(multi.sum()),
        col("frauds_in_repeated_groups"): int(df.loc[multi.to_numpy(), target].sum()),
        col("max_group_size"): int(sizes.max()),
    }


def stratified_split(
    df: pd.DataFrame,
    target: str = TARGET,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    groups: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
    """Partición estratificada en train/val/test; si se dan ``groups``, también respeta los grupos.

    Con grupos, se parten los **grupos** (estratificados por si el grupo contiene
    algún fraude) y luego cada fila sigue a su grupo. Como casi todos los grupos
    tienen una sola fila, las proporciones de filas quedan muy cerca de las pedidas.

    Returns:
        Diccionario ``{"train", "val", "test"}`` con DataFrames que conservan el índice original.
    """
    if abs(train_size + val_size + test_size - 1.0) > 1e-9:
        raise ValueError(tr("train_size + val_size + test_size debe ser 1", "train_size + val_size + test_size must equal 1"))
    relative_test = test_size / (val_size + test_size)
    if groups is None:
        train, temp = train_test_split(df, train_size=train_size, stratify=df[target], random_state=random_state)
        val, test = train_test_split(temp, test_size=relative_test, stratify=temp[target], random_state=random_state)
        return {"train": train, "val": val, "test": test}

    group_ids = pd.Series(np.asarray(groups), index=df.index, name="group_id")
    group_label = df[target].groupby(group_ids).max()
    train_groups, temp_groups = train_test_split(
        group_label.index.to_numpy(), train_size=train_size, stratify=group_label.to_numpy(), random_state=random_state
    )
    temp_label = group_label.loc[temp_groups]
    val_groups, test_groups = train_test_split(
        temp_groups, test_size=relative_test, stratify=temp_label.to_numpy(), random_state=random_state
    )
    assignment = {g: "train" for g in train_groups} | {g: "val" for g in val_groups} | {g: "test" for g in test_groups}
    split_of_row = group_ids.map(assignment)
    return {name: df.loc[split_of_row == name] for name in SPLIT_NAMES}


def temporal_split(
    df: pd.DataFrame,
    time_column: str = "Time",
    train_size: float = 0.70,
    val_size: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Partición temporal: entrena con el pasado y evalúa con lo más reciente.

    Se usa como chequeo de robustez: imita mejor el uso real de un detector de
    fraude, que siempre puntúa transacciones posteriores a las de entrenamiento.
    """
    ordered = df.sort_values(time_column, kind="mergesort")
    n_rows = len(ordered)
    train_end = int(round(train_size * n_rows))
    val_end = int(round((train_size + val_size) * n_rows))
    return {
        "train": ordered.iloc[:train_end],
        "val": ordered.iloc[train_end:val_end],
        "test": ordered.iloc[val_end:],
    }


def split_summary(splits: dict[str, pd.DataFrame], target: str = TARGET) -> pd.DataFrame:
    """Tabla con tamaño, fraudes y tasa de fraude de cada partición."""
    total = sum(len(part) for part in splits.values())
    rows = []
    for name, part in splits.items():
        rows.append(
            {
                col("split"): name,
                col("rows"): len(part),
                col("share"): len(part) / total,
                col("frauds"): int(part[target].sum()),
                col("fraud_rate_pct"): 100 * float(part[target].mean()),
            }
        )
    return pd.DataFrame(rows).set_index(col("split"))


def save_splits(
    splits: dict[str, pd.DataFrame],
    out_dir: Path,
    dataset_info: DatasetInfo,
    extra: dict[str, object] | None = None,
) -> dict[str, Path]:
    """Guarda cada partición en Parquet junto con un manifiesto con hashes y tamaños.

    Returns:
        Rutas de los Parquet y del manifiesto (clave ``"manifest"``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    manifest: dict[str, object] = {"dataset": dataset_info.as_dict(), "splits": {}}
    for name, part in splits.items():
        path = out_dir / f"{name}.parquet"
        part.to_parquet(path, index=True)
        paths[name] = path
        manifest["splits"][name] = {  # type: ignore[index]
            "rows": len(part),
            "frauds": int(part[TARGET].sum()),
            "content_sha256": dataframe_sha256(part),
        }
    if extra:
        manifest.update(extra)
    paths["manifest"] = save_json(manifest, out_dir / "split_manifest.json")
    logger.info(tr("Particiones guardadas en %s", "Splits saved to %s"), out_dir)
    return paths
