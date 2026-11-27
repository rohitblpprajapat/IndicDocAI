"""Database models, session management, and DB-backed duplicate checker."""

from indicdocai.db.models import Base, DocumentRecord
from indicdocai.db.session import DatabaseDuplicateChecker, get_db_session, init_db

__all__ = [
    "Base",
    "DatabaseDuplicateChecker",
    "DocumentRecord",
    "get_db_session",
    "init_db",
]
