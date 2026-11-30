"""SQLAlchemy 2.0 ORM models for processed documents and human review."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for IndicDocAI ORM models."""


def normalize_gstin(value: str | None) -> str | None:
    """Upper-case and strip a GSTIN; empty values become ``None``."""
    if value is None:
        return None
    cleaned = value.strip().upper()
    return cleaned or None


def normalize_invoice_number(value: str | None) -> str | None:
    """Strip an invoice number; empty values become ``None``."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


class DocumentRecord(Base):
    """Persisted document processing job, payload, and review status."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("supplier_gstin", "invoice_number", name="uq_documents_gstin_invoice"),
        Index("ix_documents_status", "status"),
        Index("ix_documents_created_at", "created_at"),
        Index("ix_documents_needs_review", "needs_review"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    engine_key: Mapped[str] = mapped_column(String(64), nullable=False, default="mock")
    num_pages: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    overall_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    needs_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    supplier_gstin: Mapped[str | None] = mapped_column(String(15), nullable=True, index=True)
    invoice_number: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    review_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    storage_dir: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
