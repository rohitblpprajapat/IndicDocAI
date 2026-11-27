"""Inspect a Hugging Face document dataset schema without committing raw data.

Logs dataset metadata, available splits, feature types, and sanitized sample
key/shape summaries using streaming mode so disk usage stays minimal.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
LOGGER = logging.getLogger("inspect_dataset")


def summarize_value(value: Any) -> Any:
    """Convert sample values into safe structural summaries without dumping binaries."""
    if isinstance(value, Image.Image):
        return {
            "type": "PIL.Image",
            "mode": value.mode,
            "size": list(value.size),
        }
    if isinstance(value, dict):
        return {k: summarize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return {
            "type": "list",
            "length": len(value),
            "first_item": summarize_value(value[0]) if value else None,
        }
    if isinstance(value, str):
        preview = value[:160].replace("\n", "\\n")
        return {
            "type": "str",
            "length": len(value),
            "preview": preview,
        }
    return {"type": type(value).__name__, "value": repr(value)[:120]}


def inspect_dataset(
    dataset_id: str,
    split: str | None,
    num_samples: int,
    output_path: Path | None,
) -> dict[str, Any]:
    """Inspect Hugging Face Hub dataset info and stream sample structures."""
    api = HfApi()
    LOGGER.info("Fetching Hub metadata for %s", dataset_id)
    info = api.dataset_info(dataset_id)

    card_data = info.card_data.to_dict() if info.card_data else {}
    summary: dict[str, Any] = {
        "dataset_id": dataset_id,
        "sha": info.sha,
        "license": card_data.get("license"),
        "tags": info.tags or [],
        "splits": {},
        "sample_structures": [],
    }

    builder_ds = load_dataset(dataset_id, split=split, streaming=True)
    if split is None and hasattr(builder_ds, "keys"):
        available_splits = list(builder_ds.keys())
        target_split = available_splits[0]
        stream = builder_ds[target_split]
        summary["available_splits"] = available_splits
    else:
        target_split = split or "train"
        stream = builder_ds
        summary["available_splits"] = [target_split]

    LOGGER.info("Streaming up to %d samples from split '%s'", num_samples, target_split)
    features_repr = (
        {k: str(v) for k, v in stream.features.items()}
        if getattr(stream, "features", None)
        else {}
    )
    summary["features"] = features_repr

    for idx, row in enumerate(stream):
        if idx >= num_samples:
            break
        LOGGER.info("Inspected sample %d/%d", idx + 1, num_samples)
        summary["sample_structures"].append(
            {
                "index": idx,
                "columns": {k: summarize_value(v) for k, v in row.items()},
            }
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        LOGGER.info("Wrote dataset inspection summary to %s", output_path)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Hugging Face dataset schema.")
    parser.add_argument(
        "--dataset-id",
        default="hyperbots-inc/synthetic-hindi-business-documents",
        help="Hugging Face dataset repository ID.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Optional split name; defaults to inspecting available splits.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=3,
        help="Number of streamed samples to summarize.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path for the schema summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = inspect_dataset(
        dataset_id=args.dataset_id,
        split=args.split,
        num_samples=args.num_samples,
        output_path=args.output,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
