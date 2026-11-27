"""Base interface for pluggable OCR and document-VLM engines."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from indicdocai.schemas.document import OCRPageResult


class OCRAdapter(ABC):
    """Uniform model-adapter interface for OCR engines and document VLMs.

    Implementations must support explicit ``warmup`` and ``unload`` lifecycle
    hooks so multiple models can be benchmarked sequentially within a 4 GB VRAM
    budget without out-of-memory errors.
    """

    engine_name: str
    model_version: str
    supported_scripts: tuple[str, ...]

    @abstractmethod
    def warmup(self) -> None:
        """Load model weights onto the configured execution device."""

    @abstractmethod
    def recognize_page(
        self,
        image_bgr: np.ndarray,
        page_index: int = 0,
    ) -> OCRPageResult:
        """Run text/document recognition on a single BGR page image."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and clear GPU cache if applicable."""

    def __enter__(self) -> OCRAdapter:
        self.warmup()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.unload()
