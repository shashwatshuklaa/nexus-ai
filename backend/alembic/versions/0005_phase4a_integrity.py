"""Phase 4A DB integrity: composite tenant FKs and single active ingestion job index.

Revision ID: 0005_phase4a_integrity
Revises: 0004_documents_pgvector
Create Date: 2026-12-30 14:40:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0005_phase4a_integrity"
down_revision: str | Sequence[str] | None = "0004_documents_pgvector"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.create_unique_constraint(
            op.f("uq_documents_id_organization"),
            ["id", "organization_id"],
        )

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_constraint(
            op.f("fk_document_chunks_document_id_documents"),
            type_="foreignkey",
        )
        batch_op.create_foreign_key(
            "fk_document_chunks_doc_org_documents",
            "documents",
            ["document_id", "organization_id"],
            ["id", "organization_id"],
            ondelete="CASCADE",
        )

    with op.batch_alter_table("ingestion_jobs") as batch_op:
        batch_op.drop_constraint(
            op.f("fk_ingestion_jobs_document_id_documents"),
            type_="foreignkey",
        )
        batch_op.create_foreign_key(
            "fk_ingestion_jobs_doc_org_documents",
            "documents",
            ["document_id", "organization_id"],
            ["id", "organization_id"],
            ondelete="CASCADE",
        )

    op.create_index(
        "uq_ingestion_jobs_one_active_per_document",
        "ingestion_jobs",
        ["document_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
        sqlite_where=sa.text("status IN ('queued', 'running')"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_ingestion_jobs_one_active_per_document",
        table_name="ingestion_jobs",
    )

    with op.batch_alter_table("ingestion_jobs") as batch_op:
        batch_op.drop_constraint(
            "fk_ingestion_jobs_doc_org_documents",
            type_="foreignkey",
        )
        batch_op.create_foreign_key(
            op.f("fk_ingestion_jobs_document_id_documents"),
            "documents",
            ["document_id"],
            ["id"],
            ondelete="CASCADE",
        )

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_constraint(
            "fk_document_chunks_doc_org_documents",
            type_="foreignkey",
        )
        batch_op.create_foreign_key(
            op.f("fk_document_chunks_document_id_documents"),
            "documents",
            ["document_id"],
            ["id"],
            ondelete="CASCADE",
        )

    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_constraint(
            op.f("uq_documents_id_organization"),
            type_="unique",
        )
