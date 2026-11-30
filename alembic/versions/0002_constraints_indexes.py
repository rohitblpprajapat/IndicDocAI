"""Unique (supplier_gstin, invoice_number) and status/created_at/needs_review indexes."""

from __future__ import annotations

from alembic import op

revision = "0002_constraints_indexes"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch:
        batch.create_unique_constraint(
            "uq_documents_gstin_invoice", ["supplier_gstin", "invoice_number"]
        )
    op.create_index("ix_documents_status", "documents", ["status"])
    op.create_index("ix_documents_created_at", "documents", ["created_at"])
    op.create_index("ix_documents_needs_review", "documents", ["needs_review"])


def downgrade() -> None:
    op.drop_index("ix_documents_needs_review", table_name="documents")
    op.drop_index("ix_documents_created_at", table_name="documents")
    op.drop_index("ix_documents_status", table_name="documents")
    with op.batch_alter_table("documents") as batch:
        batch.drop_constraint("uq_documents_gstin_invoice", type_="unique")
