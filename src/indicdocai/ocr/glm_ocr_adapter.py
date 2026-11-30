"""GLM-OCR (0.9B) Hugging Face Transformers adapter for local 4 GB VRAM inference."""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from indicdocai.ocr.base import OCRAdapter
from indicdocai.ocr.vlm_common import (
    DEFAULT_MAX_NEW_TOKENS,
    check_vram_budget,
    confidence_from_scores,
    resolve_torch_dtype,
    unload_model,
)
from indicdocai.ocr.vram import track_peak_vram_mb
from indicdocai.schemas.document import OCRPageResult


class GLMOCRAdapter(OCRAdapter):
    """Adapter for ``zai-org/GLM-OCR`` using Transformers in float16 on CUDA."""

    def __init__(
        self,
        engine_name: str = "glm_ocr",
        model_id: str = "zai-org/GLM-OCR",
        supported_scripts: tuple[str, ...] = ("en", "zh", "multilingual"),
        device: str = "cuda",
        prompt: str = "Text Recognition:",
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        precision: str = "fp16",
        estimated_vram_mb: float | None = None,
        max_vram_mb: float | None = None,
        allow_vram_overcommit: bool = False,
    ) -> None:
        self.engine_name = engine_name
        self.model_id = model_id
        self.model_version = model_id
        self.supported_scripts = supported_scripts
        self.device = device
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.precision = precision
        self.estimated_vram_mb = estimated_vram_mb
        self.max_vram_mb = max_vram_mb
        self.allow_vram_overcommit = allow_vram_overcommit
        self.last_metadata: dict[str, Any] = {}
        self._processor: Any = None
        self._model: Any = None

    def warmup(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "GLM-OCR requires `torch` and `transformers`. Install with "
                "`pip install -e '.[vlm]'`."
            ) from exc

        use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        if use_cuda:
            check_vram_budget(
                self.engine_name,
                self.device,
                self.estimated_vram_mb,
                self.max_vram_mb,
                self.allow_vram_overcommit,
            )
        dtype = resolve_torch_dtype(self.precision, use_cuda)
        target_device = "cuda:0" if use_cuda else "cpu"

        processor_cls: Any = AutoProcessor
        model_cls: Any = AutoModelForImageTextToText
        self._processor = processor_cls.from_pretrained(self.model_id)
        self._model = model_cls.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        ).to(target_device)
        self._model.eval()

    def recognize_page(
        self,
        image_bgr: np.ndarray,
        page_index: int = 0,
    ) -> OCRPageResult:
        if self._model is None or self._processor is None:
            self.warmup()

        import torch

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": self.prompt},
                ],
            }
        ]

        t0 = time.perf_counter()
        with track_peak_vram_mb(self.device) as vram:
            inputs = self._processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self._model.device)

            with torch.no_grad():
                generation = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            generated_ids = getattr(generation, "sequences", generation)
            scores = getattr(generation, "scores", None)
            input_len = int(inputs["input_ids"].shape[1])
            output_tokens = generated_ids[:, input_len:]
            decoded = self._processor.batch_decode(
                output_tokens,
                skip_special_tokens=True,
            )[0]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        full_text = str(decoded).strip()
        confidence, source = confidence_from_scores(scores, output_tokens[0], full_text)
        self.last_metadata = {"confidence_source": source}

        return OCRPageResult(
            page_index=page_index,
            engine_name=self.engine_name,
            model_version=self.model_version,
            full_text=full_text,
            words=[],
            mean_confidence=confidence,
            latency_ms=latency_ms,
            peak_vram_mb=vram.peak_mb,
        )

    def unload(self) -> None:
        model = self._model
        self._model = None
        self._processor = None
        unload_model(model)
