"""Add PostgreSQL GIN full-text search indexes for hybrid vector + lexical RAG retrieval.

Revision ID: 0006_rag_hybrid_fts
Revises: 0005_phase4a_integrity
Create Date: 2026-12-30 15:20:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0006_rag_hybrid_fts"
down_revision: str | Sequence[str] | None = "0005_phase4a_integrity"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    # Replace code/ID separators with spaces so PostgreSQL does not tokenize hyphenated
    # identifiers like `EXP-204` or `INV-2026-0891` as negative integer lexemes (`-204`).
    op.execute(
        sa.text(
            "CREATE INDEX ix_document_chunks_fts_simple ON document_chunks "
            "USING gin (to_tsvector('simple', "
            "translate(coalesce(section_title, '') || ' ' || content, '-_/:.', '     ')))"
        )
    )
    op.execute(
        sa.text(
            "CREATE INDEX ix_document_chunks_fts_english ON document_chunks "
            "USING gin (to_tsvector('english', coalesce(section_title, '') || ' ' || content))"
        )
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return

    op.execute(sa.text("DROP INDEX IF EXISTS ix_document_chunks_fts_english"))
    op.execute(sa.text("DROP INDEX IF EXISTS ix_document_chunks_fts_simple"))
