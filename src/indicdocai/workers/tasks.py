"""Async Celery task executing the IndicDocAI document pipeline."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2

from indicdocai.config import load_app_config
from indicdocai.db.models import DocumentRecord
from indicdocai.db.session import DatabaseDuplicateChecker, SessionLocal, init_db
from indicdocai.ingestion.loader import load_document
from indicdocai.pipeline import DocumentPipeline
from indicdocai.workers.celery_app import celery_app


def _persist_page_previews(raw_bytes: bytes, filename: str, storage_dir: Path) -> None:
    """Render and save PNG page previews for the React bounding-box overlay viewer."""
    cfg = load_app_config()
    storage_dir.mkdir(parents=True, exist_ok=True)
    pages = load_document(raw_bytes, filename=filename, config=cfg.ingestion)
    for page in pages:
        out_path = storage_dir / f"page_{page.page_index}.png"
        cv2.imwrite(str(out_path), page.image_bgr)


@celery_app.task(name="indicdocai.process_document")  # type: ignore[untyped-decorator]
def process_document_task(
    document_id: str,
    file_bytes_b64: str,
    filename: str,
    engine_key: str = "mock",
    storage_dir: str | None = None,
) -> dict[str, object]:
    """Run ``DocumentPipeline`` asynchronously and persist result to PostgreSQL/SQLite."""
    init_db()
    raw_bytes = base64.b64decode(file_bytes_b64.encode("ascii"))

    with SessionLocal() as session:
        record = session.get(DocumentRecord, document_id)
        if record is not None:
            record.status = "processing"
            session.commit()

        try:
            if storage_dir:
                _persist_page_previews(raw_bytes, filename, Path(storage_dir))

            checker = DatabaseDuplicateChecker(session)
            pipeline = DocumentPipeline(engine_key=engine_key, duplicate_checker=checker)
            result = pipeline.process_document(
                raw_bytes,
                filename=filename,
                document_id=document_id,
            )
            if record is not None:
                record.status = "completed"
                record.num_pages = result.num_pages
                record.overall_confidence = result.overall_confidence
                record.needs_review = result.needs_review
                record.supplier_gstin = result.extracted.supplier.gstin
                record.invoice_number = result.extracted.invoice_number
                record.result_json = result.model_dump_json()
                session.commit()
            return {"document_id": document_id, "status": "completed"}
        except Exception as exc:  # noqa: BLE001
            if record is not None:
                record.status = "failed"
                record.error_message = str(exc)
                session.commit()
            return {"document_id": document_id, "status": "failed", "error": str(exc)}
