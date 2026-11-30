"""Async Celery task executing the IndicDocAI document pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
from sqlalchemy.exc import IntegrityError

from indicdocai.config import load_app_config
from indicdocai.db.models import DocumentRecord, normalize_gstin, normalize_invoice_number
from indicdocai.db.session import DatabaseDuplicateChecker, SessionLocal, init_db
from indicdocai.ingestion.loader import load_document
from indicdocai.pipeline import DocumentPipeline
from indicdocai.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (OSError, ConnectionError, TimeoutError)
MAX_RETRIES = 2


def _persist_page_previews(raw_bytes: bytes, filename: str, storage_dir: Path) -> None:
    """Render and save PNG page previews for the React bounding-box overlay viewer."""
    cfg = load_app_config()
    storage_dir.mkdir(parents=True, exist_ok=True)
    pages = load_document(raw_bytes, filename=filename, config=cfg.ingestion)
    for page in pages:
        out_path = storage_dir / f"page_{page.page_index}.png"
        cv2.imwrite(str(out_path), page.image_bgr)


def apply_result_to_record(session: Any, record: DocumentRecord, result: Any) -> None:
    """Store a pipeline result on ``record`` and commit; duplicates keep keys null."""
    record.status = "completed"
    record.error_message = None
    record.num_pages = result.num_pages
    record.overall_confidence = result.overall_confidence
    record.needs_review = result.needs_review
    record.supplier_gstin = normalize_gstin(result.extracted.supplier.gstin)
    record.invoice_number = normalize_invoice_number(result.extracted.invoice_number)
    record.result_json = result.model_dump_json()
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        record = session.merge(record)
        record.status = "completed"
        record.num_pages = result.num_pages
        record.overall_confidence = result.overall_confidence
        record.needs_review = True
        record.supplier_gstin = None
        record.invoice_number = None
        record.result_json = result.model_dump_json()
        record.error_message = "Duplicate invoice: supplier GSTIN and invoice number already exist."
        session.commit()


def _mark_failed(document_id: str, message: str) -> None:
    with SessionLocal() as session:
        record = session.get(DocumentRecord, document_id)
        if record is not None:
            record.status = "failed"
            record.error_message = message
            session.commit()


@celery_app.task(  # type: ignore[untyped-decorator]
    bind=True, name="indicdocai.process_document", max_retries=MAX_RETRIES
)
def process_document_task(
    self: Any,
    document_id: str,
    file_path: str,
    filename: str,
    engine_key: str = "mock",
    storage_dir: str | None = None,
) -> dict[str, object]:
    """Run ``DocumentPipeline`` for a stored upload and persist the result."""
    init_db()
    with SessionLocal() as session:
        record = session.get(DocumentRecord, document_id)
        if record is None:
            logger.warning("Document %s not found; skipping task", document_id)
            return {"document_id": document_id, "status": "missing"}
        if record.status == "completed":
            logger.info("Document %s already completed; skipping", document_id)
            return {"document_id": document_id, "status": "completed"}
        record.status = "processing"
        session.commit()

        try:
            raw_bytes = Path(file_path).read_bytes()
            if storage_dir:
                _persist_page_previews(raw_bytes, filename, Path(storage_dir))
            checker = DatabaseDuplicateChecker(session)
            pipeline = DocumentPipeline(engine_key=engine_key, duplicate_checker=checker)
            result = pipeline.process_document(
                raw_bytes, filename=filename, document_id=document_id
            )
            apply_result_to_record(session, record, result)
            return {"document_id": document_id, "status": "completed"}
        except TRANSIENT_ERRORS as exc:
            session.rollback()
            retries = int(getattr(self.request, "retries", 0) or 0)
            if retries < MAX_RETRIES:
                logger.warning("Transient error on %s, retrying: %s", document_id, exc)
                raise self.retry(exc=exc, countdown=5) from exc
            logger.exception("Document %s failed after retries", document_id)
            _mark_failed(document_id, str(exc))
            return {"document_id": document_id, "status": "failed", "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            session.rollback()
            logger.exception("Document %s failed", document_id)
            _mark_failed(document_id, str(exc))
            return {"document_id": document_id, "status": "failed", "error": str(exc)}
