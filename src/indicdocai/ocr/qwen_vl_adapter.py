"""Qwen3-VL (2B / 4B Instruct) Hugging Face Transformers adapter for full-page OCR.

The model is prompted to transcribe the whole page as plain text in reading order,
which is what the downstream extractor consumes. Sized for a 4 GB Turing GPU:
fp16 compute (no bf16 / FlashAttention2), optional bitsandbytes 4-/8-bit weights,
and a ``max_pixels`` cap on the image so the visual token count stays bounded.
"""

from __future__ import annotations

import math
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

FULL_PAGE_PROMPT = (
    "Transcribe all text in this document image exactly as written, in reading order "
    "(top to bottom, left to right). Keep Hindi (Devanagari) and English text and all "
    "numbers, GSTINs, dates and amounts exactly as printed. Output plain text only, one "
    "line of the document per line; for table rows put the cells on one line separated "
    "by ' | '. Do not translate, summarise, explain or add markdown."
)

FIELD_PROMPT = (
    "Transcribe this Indian GST business document as plain text in reading order. Be "
    "especially exact with the document/invoice number, date, seller name, seller GSTIN "
    "and the grand total, copying them character for character with their printed "
    "labels. Keep Hindi and English as printed, one document line per line, table cells "
    "separated by ' | '. Do not translate or add commentary."
)

PROMPTS = {"full_page": FULL_PAGE_PROMPT, "fields": FIELD_PROMPT}


class _ChosenTokenLogProbRecorder:
    """Logits processor that records the log-prob of the greedy (argmax) token per step.

    Storing one float per step avoids ``output_scores=True``, which keeps a full-vocab
    logits tensor per generated token on the GPU (~1 GB for 4k tokens with Qwen's
    ~151k vocab) and does not fit in 4 GB. Must run last and only under greedy decoding.
    """

    def __init__(self) -> None:
        self.log_probs: list[float] = []

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        import torch

        log_probs = torch.log_softmax(scores[0].float(), dim=-1)
        self.log_probs.append(float(log_probs.max()))
        return scores

    def confidence(self, text: str) -> tuple[float, str]:
        if not text.strip() or not self.log_probs:
            return confidence_from_scores(None, None, text)
        conf = math.exp(sum(self.log_probs) / len(self.log_probs))
        return max(0.0, min(1.0, conf)), "token_probs"


class QwenVLAdapter(OCRAdapter):
    """Adapter for ``Qwen/Qwen3-VL-*-Instruct`` via ``AutoModelForImageTextToText``."""

    def __init__(
        self,
        engine_name: str = "qwen3_vl_2b",
        model_id: str = "Qwen/Qwen3-VL-2B-Instruct",
        supported_scripts: tuple[str, ...] = ("hi", "en", "multilingual"),
        device: str = "cuda",
        prompt: str = "full_page",
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        precision: str = "fp16",
        quantization: str | None = None,
        max_pixels: int | None = None,
        estimated_vram_mb: float | None = None,
        max_vram_mb: float | None = None,
        allow_vram_overcommit: bool = False,
    ) -> None:
        if quantization not in (None, "none", "4bit", "8bit"):
            raise ValueError(f"Unsupported quantization '{quantization}' (use 4bit, 8bit or none)")
        self.engine_name = engine_name
        self.model_id = model_id
        self.model_version = model_id
        self.supported_scripts = supported_scripts
        self.device = device
        # A key of PROMPTS selects a built-in prompt; any other string is used verbatim.
        self.prompt = PROMPTS.get(prompt, prompt)
        self.max_new_tokens = max_new_tokens
        self.precision = precision
        self.quantization = None if quantization == "none" else quantization
        self.max_pixels = max_pixels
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
                "Qwen3-VL requires `torch` and `transformers`. Install with "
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

        processor_kwargs: dict[str, Any] = {}
        if self.max_pixels:
            processor_kwargs["max_pixels"] = int(self.max_pixels)
        processor_cls: Any = AutoProcessor
        self._processor = processor_cls.from_pretrained(self.model_id, **processor_kwargs)

        model_kwargs: dict[str, Any] = {"dtype": dtype}
        if use_cuda and self.quantization:
            from transformers import BitsAndBytesConfig

            if self.quantization == "4bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            model_kwargs["device_map"] = {"": 0}
        model_cls: Any = AutoModelForImageTextToText
        model = model_cls.from_pretrained(self.model_id, **model_kwargs)
        if "device_map" not in model_kwargs:
            model = model.to("cuda:0" if use_cuda else "cpu")
        self._model = model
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

        recorder = _ChosenTokenLogProbRecorder()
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
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    logits_processor=[recorder],
                )

            input_len = int(inputs["input_ids"].shape[1])
            output_tokens = generated_ids[:, input_len:]
            decoded = self._processor.batch_decode(
                output_tokens,
                skip_special_tokens=True,
            )[0]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        full_text = str(decoded).strip()
        confidence, source = recorder.confidence(full_text)
        n_tokens = int(output_tokens.shape[1])
        self.last_metadata = {
            "confidence_source": source,
            "generated_tokens": n_tokens,
            "hit_max_new_tokens": n_tokens >= self.max_new_tokens,
        }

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
