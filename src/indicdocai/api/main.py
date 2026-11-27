"""FastAPI REST API for document ingestion, pipeline execution, and human review."""

from __future__ import annotations

import base64
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from indicdocai import __version__
from indicdocai.config import get_settings, load_app_config
from indicdocai.db.models import DocumentRecord
from indicdocai.db.session import DatabaseDuplicateChecker, get_db_session, init_db
from indicdocai.ingestion.loader import load_document
from indicdocai.pipeline import DocumentPipeline
from indicdocai.schemas.document import DocumentProcessingResult, ExtractedDocument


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


class DocumentDetailResponse(BaseModel):
    """Full document record including status, review metadata, and pipeline output."""

    document_id: str
    status: str
    engine_key: str
    review_notes: str | None = None
    reviewed_by: str | None = None
    result: DocumentProcessingResult | None = None


class ReviewUpdateRequest(BaseModel):
    """Payload submitted from the React review dashboard."""

    decision: Literal["approved", "rejected"]
    extracted: ExtractedDocument | None = None
    review_notes: str | None = Field(default=None, max_length=2000)
    reviewer: str | None = Field(default="reviewer", max_length=128)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "version": __version__}


@app.post("/api/v1/documents", response_model=DocumentDetailResponse)
async def upload_document(
    file: UploadFile = File(...),  # noqa: B008
    engine_key: str = Form("mock"),
    async_mode: bool = Form(False),
    session: Session = Depends(get_db_session),  # noqa: B008
) -> DocumentDetailResponse:
    """Upload a PDF or image and run the document-understanding pipeline."""
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    filename = file.filename or "document.png"
    doc_id = str(uuid.uuid4())
    settings = get_settings()
    doc_dir = settings.upload_dir / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / filename).write_bytes(raw_bytes)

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

        encoded = base64.b64encode(raw_bytes).decode("ascii")
        process_document_task.delay(
            document_id=doc_id,
            file_bytes_b64=encoded,
            filename=filename,
            engine_key=engine_key,
            storage_dir=str(doc_dir),
        )
        return DocumentDetailResponse(
            document_id=doc_id,
            status="queued",
            engine_key=engine_key,
            result=None,
        )

    cfg = load_app_config()
    pages = load_document(raw_bytes, filename=filename, config=cfg.ingestion)
    for page in pages:
        cv2.imwrite(str(doc_dir / f"page_{page.page_index}.png"), page.image_bgr)

    checker = DatabaseDuplicateChecker(session)
    pipeline = DocumentPipeline(engine_key=engine_key, duplicate_checker=checker, config=cfg)
    result = pipeline.process_document(raw_bytes, filename=filename, document_id=doc_id)

    record.status = "completed"
    record.num_pages = result.num_pages
    record.overall_confidence = result.overall_confidence
    record.needs_review = result.needs_review
    record.supplier_gstin = result.extracted.supplier.gstin
    record.invoice_number = result.extracted.invoice_number
    record.result_json = result.model_dump_json()
    session.commit()

    return DocumentDetailResponse(
        document_id=doc_id,
        status=record.status,
        engine_key=record.engine_key,
        result=result,
    )


@app.post("/api/v1/documents/batch", response_model=list[DocumentDetailResponse])
async def upload_documents_batch(
    files: list[UploadFile] = File(...),  # noqa: B008
    engine_key: str = Form("mock"),
    async_mode: bool = Form(False),
    session: Session = Depends(get_db_session),  # noqa: B008
) -> list[DocumentDetailResponse]:
    """Upload multiple PDFs or images in a single batch request."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    results: list[DocumentDetailResponse] = []
    for upload in files:
        res = await upload_document(
            file=upload,
            engine_key=engine_key,
            async_mode=async_mode,
            session=session,
        )
        results.append(res)
    return results


@app.get("/api/v1/documents", response_model=list[DocumentSummary])
def list_documents(
    limit: int = 50,
    session: Session = Depends(get_db_session),  # noqa: B008
) -> list[DocumentSummary]:
    """List recently uploaded/processed documents."""
    stmt = select(DocumentRecord).order_by(desc(DocumentRecord.created_at)).limit(limit)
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
    parsed = (
        DocumentProcessingResult.model_validate_json(record.result_json)
        if record.result_json
        else None
    )
    return DocumentDetailResponse(
        document_id=record.id,
        status=record.status,
        engine_key=record.engine_key,
        review_notes=record.review_notes,
        reviewed_by=record.reviewed_by,
        result=parsed,
    )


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

    parsed = (
        DocumentProcessingResult.model_validate_json(record.result_json)
        if record.result_json
        else None
    )
    if parsed is not None and payload.extracted is not None:
        parsed.extracted = payload.extracted
        record.supplier_gstin = payload.extracted.supplier.gstin
        record.invoice_number = payload.extracted.invoice_number
    if parsed is not None:
        parsed.needs_review = payload.decision != "approved"
        record.result_json = parsed.model_dump_json()

    record.status = payload.decision
    record.needs_review = payload.decision != "approved"
    record.review_notes = payload.review_notes
    record.reviewed_by = payload.reviewer
    session.commit()

    return DocumentDetailResponse(
        document_id=record.id,
        status=record.status,
        engine_key=record.engine_key,
        review_notes=record.review_notes,
        reviewed_by=record.reviewed_by,
        result=parsed,
    )
