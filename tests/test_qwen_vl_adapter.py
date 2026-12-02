"""Tests for the Qwen3-VL adapter with a mocked transformers model (no weights, no GPU)."""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import numpy as np
import pytest

from indicdocai.ocr.qwen_vl_adapter import (
    FULL_PAGE_PROMPT,
    QwenVLAdapter,
    _ChosenTokenLogProbRecorder,
)
from indicdocai.ocr.registry import create_ocr_adapter
from indicdocai.ocr.vlm_common import VRAMBudgetExceededError


def test_registry_builds_qwen_engines() -> None:
    adapter = create_ocr_adapter("qwen3_vl_2b", device="cpu")
    assert isinstance(adapter, QwenVLAdapter)
    assert adapter.model_id == "Qwen/Qwen3-VL-2B-Instruct"
    assert adapter.prompt == FULL_PAGE_PROMPT
    assert adapter.quantization == "4bit"
    assert adapter.max_pixels and adapter.max_pixels > 0
    four_b = create_ocr_adapter("qwen3_vl_4b", device="cpu")
    assert four_b.model_id == "Qwen/Qwen3-VL-4B-Instruct"


def test_custom_prompt_and_bad_quantization() -> None:
    assert QwenVLAdapter(prompt="Read it.").prompt == "Read it."
    assert QwenVLAdapter(quantization="none").quantization is None
    with pytest.raises(ValueError, match="quantization"):
        QwenVLAdapter(quantization="3bit")


def test_vram_guard_runs_before_model_load(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    adapter = QwenVLAdapter(device="cuda", estimated_vram_mb=9000, max_vram_mb=3800)
    with pytest.raises(VRAMBudgetExceededError, match="qwen3_vl_2b"):
        adapter.warmup()
    assert adapter._model is None


def test_recorder_confidence() -> None:
    torch = pytest.importorskip("torch")
    rec = _ChosenTokenLogProbRecorder()
    rec(None, torch.log(torch.tensor([[0.2, 0.8]])))
    rec(None, torch.log(torch.tensor([[0.5, 0.5]])))
    conf, source = rec.confidence("ab")
    assert source == "token_probs"
    assert conf == pytest.approx(math.sqrt(0.4), rel=1e-5)
    assert _ChosenTokenLogProbRecorder().confidence("") == (0.0, "empty")


class _FakeBatch(dict):
    def to(self, device: Any) -> _FakeBatch:
        return self


def _install_fake_transformers(monkeypatch: pytest.MonkeyPatch, torch: Any) -> dict[str, Any]:
    calls: dict[str, Any] = {}

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeProcessor:
            calls["processor_kwargs"] = kwargs
            return cls()

        def apply_chat_template(self, messages: Any, **kwargs: Any) -> _FakeBatch:
            calls["messages"] = messages
            return _FakeBatch(input_ids=torch.tensor([[1, 2, 3]]))

        def batch_decode(self, tokens: Any, skip_special_tokens: bool = True) -> list[str]:
            calls["decoded_tokens"] = tokens.tolist()
            return ["  बीजक संख्या: INV-1\nकुल: 100.00  "]

    class FakeModel:
        device = "cpu"

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> FakeModel:
            calls["model_kwargs"] = kwargs
            return cls()

        def to(self, device: str) -> FakeModel:
            calls["moved_to"] = device
            return self

        def eval(self) -> None:
            return None

        def generate(self, **kwargs: Any) -> Any:
            calls["generate_kwargs"] = kwargs
            for processor in kwargs["logits_processor"]:
                processor(None, torch.log(torch.tensor([[0.1, 0.9]])))
                processor(None, torch.log(torch.tensor([[0.1, 0.9]])))
            return torch.tensor([[1, 2, 3, 7, 8]])

    fake = types.ModuleType("transformers")
    fake.AutoProcessor = FakeProcessor  # type: ignore[attr-defined]
    fake.AutoModelForImageTextToText = FakeModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake)
    return calls


def test_recognize_page_with_mocked_model(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    calls = _install_fake_transformers(monkeypatch, torch)
    adapter = QwenVLAdapter(device="cpu", max_pixels=1_000_000, max_new_tokens=2)
    with adapter:
        result = adapter.recognize_page(np.zeros((40, 30, 3), dtype=np.uint8), page_index=2)

    assert calls["processor_kwargs"] == {"max_pixels": 1_000_000}
    assert "quantization_config" not in calls["model_kwargs"]
    assert calls["moved_to"] == "cpu"
    content = calls["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[1]["text"] == FULL_PAGE_PROMPT
    assert calls["generate_kwargs"]["do_sample"] is False
    assert calls["decoded_tokens"] == [[7, 8]]

    assert result.page_index == 2
    assert result.engine_name == "qwen3_vl_2b"
    assert result.full_text == "बीजक संख्या: INV-1\nकुल: 100.00"
    assert result.words == []
    assert result.mean_confidence == pytest.approx(0.9, rel=1e-5)
    assert adapter.last_metadata["generated_tokens"] == 2
    assert adapter.last_metadata["hit_max_new_tokens"] is True
    assert adapter._model is None  # unloaded on context exit
