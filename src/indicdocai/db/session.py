"""Database engine, session factory, and duplicate invoice lookup."""

from __future__ import annotations

import os
from collections.abc import Generator

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from indicdocai.db.models import (
    Base,
    DocumentRecord,
    normalize_gstin,
    normalize_invoice_number,
)

DEFAULT_DATABASE_URL = "sqlite:///./indicdocai_dev.db"


def get_database_url() -> str:
    """Resolve DATABASE_URL from environment with a local SQLite fallback."""
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def create_db_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    url = database_url or get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, future=True, connect_args=connect_args)


_ENGINE = create_db_engine()
SessionLocal = sessionmaker(bind=_ENGINE, autoflush=False, autocommit=False, expire_on_commit=False)


def configure_database(database_url: str) -> sessionmaker[Session]:
    """Rebind global engine and sessionmaker (used by tests and CLI)."""
    global _ENGINE, SessionLocal  # noqa: PLW0603
    _ENGINE = create_db_engine(database_url)
    SessionLocal = sessionmaker(
        bind=_ENGINE, autoflush=False, autocommit=False, expire_on_commit=False
    )
    init_db()
    return SessionLocal


def init_db() -> None:
    """Create tables for SQLite (tests/dev); PostgreSQL schema is managed by Alembic."""
    if _ENGINE.dialect.name == "sqlite":
        Base.metadata.create_all(bind=_ENGINE)


def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


class DatabaseDuplicateChecker:
    """Checks for prior documents sharing (supplier_gstin, invoice_number)."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def is_duplicate(
        self,
        supplier_gstin: str | None,
        invoice_number: str | None,
        document_id: str | None = None,
    ) -> bool:
        gstin = normalize_gstin(supplier_gstin)
        invoice = normalize_invoice_number(invoice_number)
        if not gstin or not invoice:
            return False
        stmt = select(DocumentRecord.id).where(
            DocumentRecord.supplier_gstin == gstin,
            DocumentRecord.invoice_number == invoice,
        )
        return any(existing_id != document_id for existing_id in self.session.scalars(stmt))
