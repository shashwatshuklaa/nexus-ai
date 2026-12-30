"""Milestone 5A: generation-based safe reindexing and persisted worker heartbeats.

Revision ID: 0007_m5a_reindex_gen_heartbeats
Revises: 0006_rag_hybrid_fts
Create Date: 2026-12-30 20:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0007_m5a_reindex_gen_heartbeats"
down_revision: str | Sequence[str] | None = "0006_rag_hybrid_fts"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.add_column(
            sa.Column(
                "active_generation",
                sa.Integer(),
                nullable=False,
                server_default="1",
            )
        )
        batch_op.create_check_constraint(
            op.f("ck_documents_positive_document_active_generation"),
            "active_generation >= 1",
        )

    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.add_column(
            sa.Column(
                "generation",
                sa.Integer(),
                nullable=False,
                server_default="1",
            )
        )
        batch_op.create_check_constraint(
            op.f("ck_document_chunks_positive_chunk_generation"),
            "generation >= 1",
        )
        batch_op.drop_constraint(
            op.f("uq_document_chunks_document_chunk_index"),
            type_="unique",
        )
        batch_op.create_unique_constraint(
            op.f("uq_document_chunks_doc_gen_chunk_index"),
            ["document_id", "generation", "chunk_index"],
        )
        batch_op.create_index(
            "ix_document_chunks_org_doc_generation",
            ["organization_id", "document_id", "generation"],
            unique=False,
        )

    with op.batch_alter_table("ingestion_jobs") as batch_op:
        batch_op.add_column(
            sa.Column(
                "target_generation",
                sa.Integer(),
                nullable=True,
            )
        )
        batch_op.create_check_constraint(
            op.f("ck_ingestion_jobs_positive_job_target_generation"),
            "target_generation IS NULL OR target_generation >= 1",
        )

    op.create_table(
        "worker_heartbeats",
        sa.Column("worker_id", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_heartbeat_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("current_job_id", sa.Uuid(), nullable=True),
        sa.Column("jobs_processed", sa.Integer(), nullable=False),
        sa.Column("jobs_succeeded", sa.Integer(), nullable=False),
        sa.Column("jobs_failed", sa.Integer(), nullable=False),
        sa.Column("jobs_retrying", sa.Integer(), nullable=False),
        sa.Column("last_job_outcome", sa.String(length=64), nullable=True),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('starting', 'idle', 'busy', 'stopping', 'stopped')",
            name=op.f("ck_worker_heartbeats_valid_worker_heartbeat_status"),
        ),
        sa.CheckConstraint(
            "jobs_processed >= 0 AND jobs_succeeded >= 0 AND jobs_failed >= 0 "
            "AND jobs_retrying >= 0",
            name=op.f("ck_worker_heartbeats_non_negative_worker_heartbeat_counters"),
        ),
        sa.PrimaryKeyConstraint("worker_id", name=op.f("pk_worker_heartbeats")),
    )
    op.create_index(
        op.f("ix_worker_heartbeats_last_heartbeat_at"),
        "worker_heartbeats",
        ["last_heartbeat_at"],
        unique=False,
    )
    op.create_index(
        "ix_worker_heartbeats_status_last_seen",
        "worker_heartbeats",
        ["status", "last_heartbeat_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_worker_heartbeats_status_last_seen", table_name="worker_heartbeats")
    op.drop_index(
        op.f("ix_worker_heartbeats_last_heartbeat_at"),
        table_name="worker_heartbeats",
    )
    op.drop_table("worker_heartbeats")

    with op.batch_alter_table("ingestion_jobs") as batch_op:
        batch_op.drop_constraint(
            op.f("ck_ingestion_jobs_positive_job_target_generation"),
            type_="check",
        )
        batch_op.drop_column("target_generation")

    # Before restoring UNIQUE(document_id, chunk_index), delete any non-active staging rows
    # so downgrade succeeds cleanly if a reindex generation was in flight.
    op.execute(
        sa.text(
            "DELETE FROM document_chunks WHERE generation <> ("
            "SELECT d.active_generation FROM documents d WHERE d.id = document_chunks.document_id)"
        )
    )
    with op.batch_alter_table("document_chunks") as batch_op:
        batch_op.drop_index("ix_document_chunks_org_doc_generation")
        batch_op.drop_constraint(
            op.f("uq_document_chunks_doc_gen_chunk_index"),
            type_="unique",
        )
        batch_op.create_unique_constraint(
            op.f("uq_document_chunks_document_chunk_index"),
            ["document_id", "chunk_index"],
        )
        batch_op.drop_constraint(
            op.f("ck_document_chunks_positive_chunk_generation"),
            type_="check",
        )
        batch_op.drop_column("generation")

    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_constraint(
            op.f("ck_documents_positive_document_active_generation"),
            type_="check",
        )
        batch_op.drop_column("active_generation")
