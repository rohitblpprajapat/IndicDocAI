"""OCR adapter abstractions and engine implementations."""

from indicdocai.ocr.base import OCRAdapter
from indicdocai.ocr.mock_adapter import MockOCRAdapter
from indicdocai.ocr.registry import create_ocr_adapter, list_configured_engines

__all__ = [
    "MockOCRAdapter",
    "OCRAdapter",
    "create_ocr_adapter",
    "list_configured_engines",
]
