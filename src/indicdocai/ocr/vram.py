"""GPU VRAM telemetry and cleanup utilities for sequential model execution."""

from __future__ import annotations

import gc
import importlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class VRAMSnapshot:
    """Measured peak GPU memory in megabytes (None when running on CPU)."""

    peak_mb: float | None = None


def _get_torch() -> object | None:
    try:
        return importlib.import_module("torch")
    except ImportError:
        logger.debug("torch not installed; skipping torch GPU handling")
        return None


@contextmanager
def track_peak_vram_mb(device: str) -> Iterator[VRAMSnapshot]:
    """Context manager capturing peak CUDA memory allocation in MiB."""
    snapshot = VRAMSnapshot(peak_mb=None)
    torch = _get_torch() if device.startswith("cuda") else None
    cuda = getattr(torch, "cuda", None) if torch is not None else None

    if cuda is not None and cuda.is_available():
        cuda.reset_peak_memory_stats()
        yield snapshot
        snapshot.peak_mb = round(float(cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    else:
        yield snapshot


def release_gpu_memory() -> None:
    """Force garbage collection and clear PyTorch/Paddle GPU caches."""
    gc.collect()
    torch = _get_torch()
    if torch is not None:
        cuda = getattr(torch, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()

    try:
        paddle = importlib.import_module("paddle")
        device_mod = getattr(paddle, "device", None)
        cuda_mod = getattr(device_mod, "cuda", None) if device_mod else None
        if cuda_mod is not None and hasattr(cuda_mod, "empty_cache"):
            cuda_mod.empty_cache()
    except ImportError:
        logger.debug("paddle not installed; skipping paddle GPU cache release")
