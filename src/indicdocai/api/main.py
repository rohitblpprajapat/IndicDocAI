"""FastAPI REST API for document ingestion, pipeline execution, and human review."""

from __future__ import annotations

import logging
import os
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from indicdocai import __version__
from indicdocai.config import get_settings, load_app_config
from indicdocai.db.models import DocumentRecord, normalize_gstin, normalize_invoice_number
from indicdocai.db.session import DatabaseDuplicateChecker, get_db_session, init_db
from indicdocai.ingestion.loader import load_document
from indicdocai.ocr.registry import list_configured_engines
from indicdocai.pipeline import DocumentPipeline
from indicdocai.schemas.document import DocumentProcessingResult, ExtractedDocument

logger = logging.getLogger(__name__)

# Decompression-bomb guard for raster uploads (~ 16k x 12k pixels).
Image.MAX_IMAGE_PIXELS = 200_000_000

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
_CHUNK_SIZE = 1024 * 1024
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def max_upload_bytes() -> int:
    return _env_int("INDICDOCAI_MAX_UPLOAD_MB", 25) * 1024 * 1024


def max_pdf_pages() -> int:
    return _env_int("INDICDOCAI_MAX_PDF_PAGES", 50)


def max_batch_files() -> int:
    return _env_int("INDICDOCAI_MAX_BATCH_FILES", 20)


def sanitize_filename(name: str | None) -> str:
    """Strip directories and unsafe characters from a client-supplied filename."""
    base = Path((name or "").replace("\\", "/")).name
    cleaned = _SAFE_CHARS.sub("", base).lstrip(".")
    return cleaned or "upload"


def _magic_matches(ext: str, head: bytes) -> bool:
    if ext == ".pdf":
        return head.startswith(b"%PDF-")
    if ext == ".png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in {".jpg", ".jpeg"}:
        return head.startswith(b"\xff\xd8\xff")
    if ext in {".tif", ".tiff"}:
        return head.startswith((b"II*\x00", b"MM\x00*"))
    if ext == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    return False


def known_engine_keys() -> set[str]:
    return {"mock", *list_configured_engines()}


async def _read_limited(file: UploadFile) -> bytes:
    limit = max_upload_bytes()
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=413, detail=f"File exceeds {limit // (1024 * 1024)} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _count_pdf_pages(raw_bytes: bytes) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(raw_bytes)
    try:
        return len(pdf)
    finally:
        pdf.close()


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    del app
    init_db()
    yield


app = FastAPI(
    title="IndicDocAI API",
    version=__version__,
    description="Multilingual Indian Document Intelligence & Human Review API",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DocumentStatus = Literal["queued", "processing", "completed", "failed", "approved", "rejected"]


class DocumentSummary(BaseModel):
    """Compact summary item for the document queue."""

    document_id: str
    source_filename: str
    status: str
    engine_key: str
    num_pages: int
    overall_confidence: float
    needs_review: bool
    invoice_number: str | None = None
    supplier_gstin: str | None = None
    error_message: str | None = None
    created_at: datetime | None = None


class DocumentDetailResponse(BaseModel):
    """Full document record including status, review metadata, and pipeline output."""

    document_id: str
    status: str
    engine_key: str
    review_notes: str | None = None
    reviewed_by: str | None = None
    error_message: str | None = None
    result: DocumentProcessingResult | None = None


class BatchItemResult(BaseModel):
    """Per-file outcome of a batch upload."""

    filename: str
    ok: bool
    status_code: int
    error: str | None = None
    document: DocumentDetailResponse | None = None


class ReviewUpdateRequest(BaseModel):
    """Payload submitted from the React review dashboard."""

    decision: Literal["approved", "rejected"]
    extracted: ExtractedDocument | None = None
    review_notes: str | None = Field(default=None, max_length=2000)
    reviewer: str | None = Field(default="reviewer", max_length=128)


def _parse_result(record: DocumentRecord) -> DocumentProcessingResult | None:
    if not record.result_json:
        return None
    try:
        return DocumentProcessingResult.model_validate_json(record.result_json)
    except ValidationError as exc:
        logger.error("Malformed result_json for %s: %s", record.id, exc)
        raise HTTPException(
            status_code=500, detail="Stored result for this document is malformed."
        ) from exc


def _detail(
    record: DocumentRecord, result: DocumentProcessingResult | None
) -> DocumentDetailResponse:
    return DocumentDetailResponse(
        document_id=record.id,
        status=record.status,
        engine_key=record.engine_key,
        review_notes=record.review_notes,
        reviewed_by=record.reviewed_by,
        error_message=record.error_message,
        result=result,
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "version": __version__}


def _run_sync_pipeline(
    session: Session, record: DocumentRecord, raw_bytes: bytes, filename: str, doc_dir: Path
) -> DocumentProcessingResult:
    from indicdocai.workers.tasks import apply_result_to_record

    cfg = load_app_config()
    pages = load_document(raw_bytes, filename=filename, config=cfg.ingestion)
    for page in pages:
        cv2.imwrite(str(doc_dir / f"page_{page.page_index}.png"), page.image_bgr)
    checker = DatabaseDuplicateChecker(session)
    pipeline = DocumentPipeline(engine_key=record.engine_key, duplicate_checker=checker, config=cfg)
    result = pipeline.process_document(raw_bytes, filename=filename, document_id=record.id)
    apply_result_to_record(session, record, result)
    return result


@app.post("/api/v1/documents", response_model=DocumentDetailResponse)
async def upload_document(
    file: UploadFile = File(...),  # noqa: B008
    engine_key: str = Form("mock"),
    async_mode: bool = Form(False),
    session: Session = Depends(get_db_session),  # noqa: B008
) -> DocumentDetailResponse:
    """Upload a PDF or image and run the document-understanding pipeline."""
    if engine_key not in known_engine_keys():
        raise HTTPException(status_code=422, detail=f"Unknown engine_key '{engine_key}'.")

    filename = sanitize_filename(file.filename)
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported file type '{ext or 'none'}'.")

    raw_bytes = await _read_limited(file)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if not _magic_matches(ext, raw_bytes[:16]):
        raise HTTPException(status_code=415, detail="File content does not match its extension.")
    if ext == ".pdf":
        try:
            n_pages = _count_pdf_pages(raw_bytes)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail="Unreadable PDF.") from exc
        if n_pages > max_pdf_pages():
            raise HTTPException(
                status_code=422, detail=f"PDF has {n_pages} pages; limit is {max_pdf_pages()}."
            )

    doc_id = str(uuid.uuid4())
    settings = get_settings()
    doc_dir = (settings.upload_dir / doc_id).resolve()
    doc_dir.mkdir(parents=True, exist_ok=True)
    file_path = (doc_dir / filename).resolve()
    if not file_path.is_relative_to(doc_dir):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    file_path.write_bytes(raw_bytes)

    record = DocumentRecord(
        id=doc_id,
        source_filename=filename,
        status="queued" if async_mode else "processing",
        engine_key=engine_key,
        storage_dir=str(doc_dir),
    )
    session.add(record)
    session.commit()

    if async_mode:
        from indicdocai.workers.tasks import process_document_task

        process_document_task.delay(
            document_id=doc_id,
            file_path=str(file_path),
            filename=filename,
            engine_key=engine_key,
            storage_dir=str(doc_dir),
        )
        return _detail(record, None)

    try:
        result = await run_in_threadpool(
            _run_sync_pipeline, session, record, raw_bytes, filename, doc_dir
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Sync processing failed for %s", doc_id)
        session.rollback()
        record.status = "failed"
        record.error_message = str(exc) or exc.__class__.__name__
        session.commit()
        raise HTTPException(
            status_code=500, detail=f"Processing failed: {record.error_message}"
        ) from exc

    return _detail(record, result)


@app.post("/api/v1/documents/batch", response_model=list[BatchItemResult])
async def upload_documents_batch(
    files: list[UploadFile] = File(...),  # noqa: B008
    engine_key: str = Form("mock"),
    async_mode: bool = Form(False),
    session: Session = Depends(get_db_session),  # noqa: B008
) -> list[BatchItemResult]:
    """Upload multiple files; each file gets its own ok/error result."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > max_batch_files():
        raise HTTPException(
            status_code=413, detail=f"Too many files; limit is {max_batch_files()}."
        )
    results: list[BatchItemResult] = []
    for upload in files:
        name = sanitize_filename(upload.filename)
        try:
            doc = await upload_document(
                file=upload, engine_key=engine_key, async_mode=async_mode, session=session
            )
            results.append(BatchItemResult(filename=name, ok=True, status_code=200, document=doc))
        except HTTPException as exc:
            results.append(
                BatchItemResult(
                    filename=name, ok=False, status_code=exc.status_code, error=str(exc.detail)
                )
            )
    return results


@app.get("/api/v1/documents", response_model=list[DocumentSummary])
def list_documents(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    status: DocumentStatus | None = None,
    session: Session = Depends(get_db_session),  # noqa: B008
) -> list[DocumentSummary]:
    """List recently uploaded/processed documents."""
    stmt = select(DocumentRecord)
    if status is not None:
        stmt = stmt.where(DocumentRecord.status == status)
    stmt = stmt.order_by(desc(DocumentRecord.created_at)).offset(offset).limit(limit)
    rows = list(session.scalars(stmt))
    return [
        DocumentSummary(
            document_id=r.id,
            source_filename=r.source_filename,
            status=r.status,
            engine_key=r.engine_key,
            num_pages=r.num_pages,
            overall_confidence=r.overall_confidence,
            needs_review=r.needs_review,
            invoice_number=r.invoice_number,
            supplier_gstin=r.supplier_gstin,
            error_message=r.error_message,
            created_at=r.created_at,
        )
        for r in rows
    ]


@app.get("/api/v1/documents/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: str,
    session: Session = Depends(get_db_session),  # noqa: B008
) -> DocumentDetailResponse:
    """Fetch full processing result and review status for one document."""
    record = session.get(DocumentRecord, document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return _detail(record, _parse_result(record))


@app.get("/api/v1/documents/{document_id}/page/{page_index}")
def get_document_page_image(
    document_id: str,
    page_index: int,
    session: Session = Depends(get_db_session),  # noqa: B008
) -> FileResponse:
    """Serve rendered PNG page preview for bounding-box inspection in the UI."""
    record = session.get(DocumentRecord, document_id)
    if record is None or not record.storage_dir:
        raise HTTPException(status_code=404, detail="Document page not found.")
    img_path = Path(record.storage_dir) / f"page_{page_index}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Page image not found.")
    return FileResponse(path=img_path, media_type="image/png")


@app.patch("/api/v1/documents/{document_id}/review", response_model=DocumentDetailResponse)
def review_document(
    document_id: str,
    payload: ReviewUpdateRequest,
    session: Session = Depends(get_db_session),  # noqa: B008
) -> DocumentDetailResponse:
    """Apply human-review corrections and approve or reject a document."""
    record = session.get(DocumentRecord, document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if record.status != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Only completed documents can be reviewed (status is '{record.status}').",
        )

    parsed = _parse_result(record)
    if parsed is not None and payload.extracted is not None:
        parsed.extracted = payload.extracted
        record.supplier_gstin = normalize_gstin(payload.extracted.supplier.gstin)
        record.invoice_number = normalize_invoice_number(payload.extracted.invoice_number)
    if parsed is not None:
        parsed.needs_review = payload.decision != "approved"
        record.result_json = parsed.model_dump_json()

    record.status = payload.decision
    record.needs_review = payload.decision != "approved"
    record.review_notes = payload.review_notes
    record.reviewed_by = payload.reviewer
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise HTTPException(
            status_code=409,
            detail="Another document already has this supplier GSTIN and invoice number.",
        ) from exc

    return _detail(record, parsed)
