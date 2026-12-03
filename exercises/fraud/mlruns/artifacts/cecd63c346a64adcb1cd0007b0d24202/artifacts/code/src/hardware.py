"""Detección de hardware (GPU/CPU) y parámetros de dispositivo por familia de modelo.

La presencia de una GPU NVIDIA no implica que LightGBM pueda usarla: el wheel de
PyPI se compila sin soporte GPU. Por eso se prueba un entrenamiento mínimo con
``device='gpu'`` y, si falla, se usa CPU. Los modelos de scikit-learn siempre
corren en CPU.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

from .i18n import tr
from .logging_utils import get_logger

logger = get_logger("hardware")


@dataclass(frozen=True)
class HardwareInfo:
    """Resumen del hardware detectado y del dispositivo elegido para cada familia de modelos."""

    gpu_available: bool
    gpu_name: str | None
    gpu_memory_mb: int | None
    gpu_driver: str | None
    cpu_name: str
    cpu_count: int
    lightgbm_device: str
    sklearn_device: str = "cpu"
    lightgbm_gpu_error: str | None = None

    @property
    def device(self) -> str:
        """Dispositivo efectivo del entrenamiento con aceleración opcional (LightGBM)."""
        return self.lightgbm_device

    def as_tags(self) -> dict[str, str]:
        """Etiquetas listas para ``mlflow.set_tags``."""
        return {
            "hw.device": self.device,
            "hw.gpu_available": str(self.gpu_available),
            "hw.gpu_name": self.gpu_name or "none",
            "hw.gpu_driver": self.gpu_driver or "none",
            "hw.cpu": self.cpu_name,
            "hw.cpu_count": str(self.cpu_count),
            "hw.lightgbm_device": self.lightgbm_device,
            "hw.sklearn_device": self.sklearn_device,
        }


def query_nvidia_gpu() -> tuple[str, int, str] | None:
    """Consulta ``nvidia-smi``; devuelve (nombre, memoria en MB, driver) o ``None`` si no hay GPU NVIDIA."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line for line in result.stdout.strip().splitlines() if line.strip()]
    if not lines:
        return None
    name, memory, driver = (part.strip() for part in lines[0].split(","))
    return name, int(float(memory)), driver


def probe_lightgbm_gpu(random_state: int = 42) -> tuple[bool, str | None]:
    """Entrena un modelo diminuto con ``device='gpu'`` para saber si este build de LightGBM usa la GPU.

    Returns:
        ``(True, None)`` si funciona; ``(False, motivo)`` si no.
    """
    try:
        import lightgbm as lgb
    except ImportError as exc:  # pragma: no cover - depende del entorno
        return False, tr(f"LightGBM no instalado: {exc}", f"LightGBM not installed: {exc}")
    rng = np.random.default_rng(random_state)
    features = rng.normal(size=(512, 4))
    target = (features[:, 0] > 0).astype(int)
    try:
        lgb.LGBMClassifier(device="gpu", n_estimators=2, verbose=-1).fit(features, target)
    except Exception as exc:  # LightGBMError: build sin GPU, sin OpenCL o sin dispositivo
        return False, str(exc).splitlines()[0]
    return True, None


def detect_hardware(prefer_gpu: bool = True, random_state: int = 42) -> HardwareInfo:
    """Detecta GPU/CPU y decide el dispositivo de cada familia de modelos con fallback seguro a CPU.

    Args:
        prefer_gpu: si es ``False`` se fuerza CPU aunque haya GPU (útil para comparar resultados).
        random_state: semilla del entrenamiento de prueba de LightGBM.
    """
    gpu = query_nvidia_gpu()
    lightgbm_device = "cpu"
    gpu_error: str | None = None
    if gpu is not None and prefer_gpu:
        works, gpu_error = probe_lightgbm_gpu(random_state)
        lightgbm_device = "gpu" if works else "cpu"
    elif gpu is None:
        gpu_error = tr("No se detectó GPU NVIDIA (nvidia-smi no disponible)", "No NVIDIA GPU detected (nvidia-smi not available)")
    else:
        gpu_error = tr("GPU desactivada por configuración (prefer_gpu=False)", "GPU disabled by configuration (prefer_gpu=False)")

    info = HardwareInfo(
        gpu_available=gpu is not None,
        gpu_name=gpu[0] if gpu else None,
        gpu_memory_mb=gpu[1] if gpu else None,
        gpu_driver=gpu[2] if gpu else None,
        cpu_name=platform.processor() or platform.machine(),
        cpu_count=os.cpu_count() or 1,
        lightgbm_device=lightgbm_device,
        lightgbm_gpu_error=gpu_error,
    )
    if info.gpu_available:
        logger.info(tr("GPU detectada: %s (%s MB, driver %s)", "GPU detected: %s (%s MB, driver %s)"), info.gpu_name, info.gpu_memory_mb, info.gpu_driver)
    else:
        logger.info(tr("Sin GPU NVIDIA: todo el entrenamiento usará CPU", "No NVIDIA GPU: all training will run on CPU"))
    if lightgbm_device == "cpu" and gpu_error:
        logger.warning(tr("LightGBM usará CPU. Motivo: %s", "LightGBM will use CPU. Reason: %s"), gpu_error)
    logger.info(
        tr("Dispositivos | LightGBM=%s | scikit-learn=%s | CPU lógicas=%d", "Devices | LightGBM=%s | scikit-learn=%s | logical CPUs=%d"),
        lightgbm_device, "cpu", info.cpu_count,
    )
    return info


def device_params(family: str, hardware: HardwareInfo) -> dict[str, str]:
    """Parámetros de dispositivo para una familia de modelos.

    Args:
        family: ``"lightgbm"`` o ``"sklearn"``.
        hardware: resultado de :func:`detect_hardware`.

    Returns:
        ``{"device": "gpu"|"cpu"}`` para LightGBM; ``{}`` para scikit-learn (solo CPU).
    """
    if family == "lightgbm":
        return {"device": hardware.lightgbm_device}
    return {}
