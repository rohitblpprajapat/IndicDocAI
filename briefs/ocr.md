## Goal
Fix OCR engine confidence, defaults and GPU memory handling.

## Context
Read src/indicdocai/ocr/*.py, pipeline.py, configs/ocr_engines.yaml, config.py (read only), tests/test_evaluation_and_ocr.py.

## Do
Files you own: src/indicdocai/ocr/*.py, src/indicdocai/pipeline.py, configs/ocr_engines.yaml, tests/test_evaluation_and_ocr.py, tests/test_ocr_registry.py (new). Don't touch other files.

1. VLM adapters (glm, paddleocr_vl): stop reporting 1.0. Generate with return_dict_in_generate=True, output_scores=True; confidence = geometric mean of selected-token softmax probabilities. If unavailable use 0.5 and record metadata confidence_source="unavailable". Empty text -> 0. Put the computation in a small pure helper so it is unit-testable with a fake scores tensor (skip test if torch missing).
2. max_new_tokens and precision read from the engine entry in ocr_engines.yaml (default max_new_tokens 4096).
3. unload(): move model to cpu if torch is used, drop references, gc.collect(), call vram.release_gpu_memory(). vram.py: logging.debug instead of silent pass on ImportError.
4. Use estimated_vram_mb from yaml: before loading on cuda, if it exceeds the configured max_vram_mb raise a clear error unless an `allow_vram_overcommit` flag is set.
5. registry.py: resolve the default config path relative to the repo root (from __file__), not cwd; FileNotFoundError naming the path if missing. Add public `known_engines() -> list[str]`.
6. pipeline.py: no silent "mock" default. Default engine comes from app config (ocr default engine key if present); if none configured raise ValueError with a clear message. Update your own tests to pass engine_key="mock" explicitly. If tests in files you don't own break because of this, report their names (don't edit them).

## Verify
Run on Windows from the repo root with the existing venv: `.venv\Scripts\python -m pytest ...` (set PYTHONIOENCODING=utf-8). No pip installs, no network. Do not download models. `pytest -q` on your test files (confidence helper, registry path, known_engines, VRAM guard), then full `pytest -q`.

## Done when
Your tests pass. Report changes and names of tests in other files that fail due to the pipeline default change.
