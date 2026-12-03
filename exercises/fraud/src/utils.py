"""Utilidades de reproducibilidad: semillas, versiones, hash de archivos y JSON."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from .i18n import tr

DEFAULT_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "imbalanced-learn",
    "lightgbm",
    "mlflow",
    "onnx",
    "skl2onnx",
    "onnxmltools",
    "onnxruntime",
    "shap",
    "skops",
)


def set_global_seed(seed: int) -> None:
    """Fija las semillas de ``random`` y ``numpy``, y exporta ``PYTHONHASHSEED``.

    ``PYTHONHASHSEED`` solo afecta a los subprocesos que se lancen después (p. ej.
    *workers* de joblib con ``loky``); el intérprete actual ya fijó su semilla de
    *hash* al arrancar. Los estimadores reciben además ``random_state`` explícito:
    la semilla global no basta para garantizar reproducibilidad en scikit-learn
    ni en LightGBM.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def library_versions(packages: tuple[str, ...] = DEFAULT_PACKAGES) -> dict[str, str]:
    """Devuelve la versión instalada de cada paquete (``"no instalado"`` o ``"not installed"`` si falta)."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = tr("no instalado", "not installed")
    return versions


def pip_requirements(packages: tuple[str, ...] = ("scikit-learn", "lightgbm", "numpy", "pandas", "skops")) -> list[str]:
    """Requisitos fijados para el modelo registrado en MLflow (evita la inferencia lenta de dependencias)."""
    versions = library_versions(packages)
    return [f"{name}=={versions[name]}" for name in packages if versions[name] not in {"no instalado", "not installed"}]


def git_commit(root: Path) -> str | None:
    """Commit actual del repositorio, o ``None`` si no hay git disponible."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def git_is_dirty(root: Path) -> bool | None:
    """``True`` si hay cambios sin confirmar en ``root`` (el commit no basta para reproducir), ``None`` sin git."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--", "."],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(result.stdout.strip())


def code_fingerprint(src_dir: Path) -> str:
    """SHA-256 conjunto de los ``.py`` de ``src_dir`` (nombre y contenido, en orden).

    Identifica el código exacto que produjo un run aunque no esté confirmado en git.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(src_dir).glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 de un archivo, leído por bloques para no cargarlo entero en memoria."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(tr(f"Tipo no serializable: {type(value)!r}", f"Type is not serializable: {type(value)!r}"))


def save_json(obj: Any, path: Path) -> Path:
    """Guarda ``obj`` como JSON legible (UTF-8, indentado) y devuelve la ruta."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return path
