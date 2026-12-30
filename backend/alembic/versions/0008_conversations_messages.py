"""Milestone 5C: persistent private conversations, messages, and feedback.

Revision ID: 0008_conversations_messages
Revises: 0007_m5a_reindex_gen_heartbeats
Create Date: 2026-12-31 00:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0008_conversations_messages"
down_revision: str | Sequence[str] | None = "0007_m5a_reindex_gen_heartbeats"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("creation_request_id", sa.String(length=128), nullable=True),
        sa.Column("title", sa.String(length=160), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "length(trim(title)) >= 1",
            name=op.f("ck_conversations_non_empty_conversation_title"),
        ),
        sa.CheckConstraint(
            "creation_request_id IS NULL OR length(trim(creation_request_id)) >= 1",
            name=op.f("ck_conversations_non_empty_creation_req_id"),
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            name=op.f("fk_conversations_organization_id_organizations"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_conversations_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversations")),
        sa.UniqueConstraint(
            "id",
            "organization_id",
            "user_id",
            name=op.f("uq_conversations_id_org_user"),
        ),
        sa.UniqueConstraint(
            "organization_id",
            "user_id",
            "creation_request_id",
            name=op.f("uq_conversations_org_user_creation_req"),
        ),
    )
    op.create_index(
        op.f("ix_conversations_user_id"),
        "conversations",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        "ix_conversations_org_user_updated",
        "conversations",
        ["organization_id", "user_id", "updated_at"],
        unique=False,
    )

    op.create_table(
        "conversation_messages",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("sequence_number", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("client_request_id", sa.String(length=128), nullable=True),
        sa.Column("verification_status", sa.String(length=32), nullable=False),
        sa.Column("insufficient_evidence", sa.Boolean(), nullable=False),
        sa.Column("replaced", sa.Boolean(), nullable=False),
        sa.Column("citations_json", sa.JSON(), nullable=True),
        sa.Column("model", sa.String(length=128), nullable=True),
        sa.Column("retrieved_count", sa.Integer(), nullable=True),
        sa.Column("feedback", sa.String(length=16), nullable=True),
        sa.Column("feedback_updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "role IN ('user', 'assistant')",
            name=op.f("ck_conversation_messages_valid_conv_message_role"),
        ),
        sa.CheckConstraint(
            "sequence_number >= 1",
            name=op.f("ck_conversation_messages_positive_conv_message_seq"),
        ),
        sa.CheckConstraint(
            "length(content) >= 1",
            name=op.f("ck_conversation_messages_non_empty_conv_message_content"),
        ),
        sa.CheckConstraint(
            "verification_status IN ('not_applicable', 'verified', "
            "'insufficient_evidence', 'unverified')",
            name=op.f("ck_conversation_messages_valid_conv_message_verification"),
        ),
        sa.CheckConstraint(
            "role = 'user' OR verification_status <> 'not_applicable'",
            name=op.f("ck_conversation_messages_assistant_requires_verification_status"),
        ),
        sa.CheckConstraint(
            "role = 'assistant' OR feedback IS NULL",
            name=op.f("ck_conversation_messages_feedback_only_on_assistant"),
        ),
        sa.CheckConstraint(
            "feedback IS NULL OR feedback IN ('helpful', 'not_helpful')",
            name=op.f("ck_conversation_messages_valid_conv_message_feedback"),
        ),
        sa.CheckConstraint(
            "retrieved_count IS NULL OR retrieved_count >= 0",
            name=op.f("ck_conversation_messages_non_negative_conv_retrieved_count"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id", "organization_id", "user_id"],
            [
                "conversations.id",
                "conversations.organization_id",
                "conversations.user_id",
            ],
            name=op.f("fk_conv_messages_conv_org_user"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversation_messages")),
        sa.UniqueConstraint(
            "conversation_id",
            "sequence_number",
            name=op.f("uq_conversation_messages_conv_seq"),
        ),
        sa.UniqueConstraint(
            "conversation_id",
            "client_request_id",
            "role",
            name=op.f("uq_conv_messages_idempotency"),
        ),
    )
    op.create_index(
        "ix_conv_messages_org_user_conv_seq",
        "conversation_messages",
        ["organization_id", "user_id", "conversation_id", "sequence_number"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_conv_messages_org_user_conv_seq",
        table_name="conversation_messages",
    )
    op.drop_table("conversation_messages")
    op.drop_index(
        "ix_conversations_org_user_updated",
        table_name="conversations",
    )
    op.drop_index(
        op.f("ix_conversations_user_id"),
        table_name="conversations",
    )
    op.drop_table("conversations")
