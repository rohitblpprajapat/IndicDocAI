"""Shared helpers for VLM OCR adapters: token confidence, VRAM guard, unload."""

from __future__ import annotations

import gc
import logging
import math
from collections.abc import Sequence
from typing import Any

from indicdocai.ocr.vram import release_gpu_memory

logger = logging.getLogger(__name__)

UNAVAILABLE_CONFIDENCE = 0.5
DEFAULT_MAX_NEW_TOKENS = 4096


class VRAMBudgetExceededError(RuntimeError):
    """Raised when an engine's estimated VRAM exceeds the configured budget."""


def confidence_from_scores(
    scores: Sequence[Any] | None,
    token_ids: Sequence[int] | Any | None,
    text: str,
) -> tuple[float, str]:
    """Geometric mean of selected-token softmax probabilities.

    ``scores`` is the per-step logits tuple from ``generate(output_scores=True)``
    (each tensor shaped ``[batch, vocab]``; batch row 0 is used). ``token_ids``
    are the generated tokens (excluding the prompt). Returns
    ``(confidence, source)``; source is ``"token_probs"``, ``"empty"`` or
    ``"unavailable"``.
    """
    if not text.strip():
        return 0.0, "empty"
    if scores is None or token_ids is None or len(scores) == 0:
        return UNAVAILABLE_CONFIDENCE, "unavailable"
    try:
        import torch
    except ImportError:
        return UNAVAILABLE_CONFIDENCE, "unavailable"

    ids = [int(t) for t in (token_ids.tolist() if hasattr(token_ids, "tolist") else token_ids)]
    steps = min(len(scores), len(ids))
    if steps == 0:
        return UNAVAILABLE_CONFIDENCE, "unavailable"
    log_sum = 0.0
    for step in range(steps):
        logits = scores[step]
        row = logits[0] if logits.dim() > 1 else logits
        log_probs = torch.log_softmax(row.float(), dim=-1)
        log_sum += float(log_probs[ids[step]])
    conf = math.exp(log_sum / steps)
    return max(0.0, min(1.0, conf)), "token_probs"


def check_vram_budget(
    engine_name: str,
    device: str,
    estimated_vram_mb: float | None,
    max_vram_mb: float | None,
    allow_overcommit: bool = False,
) -> None:
    """Raise ``VRAMBudgetExceededError`` if a CUDA load would exceed the budget."""
    if not device.startswith("cuda") or estimated_vram_mb is None or max_vram_mb is None:
        return
    if estimated_vram_mb > max_vram_mb and not allow_overcommit:
        raise VRAMBudgetExceededError(
            f"Engine '{engine_name}' needs ~{estimated_vram_mb} MB VRAM but max_vram_mb is "
            f"{max_vram_mb}. Use a smaller engine, device='cpu', or set "
            "allow_vram_overcommit=True."
        )


def resolve_torch_dtype(precision: str, use_cuda: bool) -> Any:
    """Map a yaml precision string to a torch dtype (fp32 on CPU)."""
    import torch

    if not use_cuda:
        return torch.float32
    return {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }.get(precision.lower(), torch.float16)


def unload_model(model: Any) -> None:
    """Move a torch model to CPU (best effort), collect garbage, free GPU caches."""
    if model is not None and hasattr(model, "to"):
        try:
            model.to("cpu")
        except Exception:  # noqa: BLE001 - best effort during teardown
            logger.debug("Could not move model to cpu during unload", exc_info=True)
    del model
    gc.collect()
    release_gpu_memory()
