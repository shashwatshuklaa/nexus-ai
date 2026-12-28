"""Phase 2 security hardening: family TTL, check constraints, and index cleanup.

Revision ID: 0003_security_hardening_phase2
Revises: 0002_organization_invitations
Create Date: 2026-12-28 21:08:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_security_hardening_phase2"
down_revision: str | Sequence[str] | None = "0002_organization_invitations"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Normalize any legacy mixed-case emails before adding lowercase CHECK constraint.
    op.execute(sa.text("UPDATE users SET email = lower(email) WHERE email <> lower(email)"))

    with op.batch_alter_table("users") as batch_op:
        batch_op.create_check_constraint(
            op.f("ck_users_lowercase_user_email"),
            "email = lower(email)",
        )

    # Add absolute refresh-token family expiration and backfill existing rows safely.
    op.add_column(
        "refresh_tokens",
        sa.Column("family_expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.execute(
        sa.text(
            "UPDATE refresh_tokens SET family_expires_at = expires_at "
            "WHERE family_expires_at IS NULL"
        )
    )

    with op.batch_alter_table("refresh_tokens") as batch_op:
        batch_op.alter_column(
            "family_expires_at",
            existing_type=sa.DateTime(timezone=True),
            nullable=False,
        )
        batch_op.create_index(
            op.f("ix_refresh_tokens_family_expires_at"),
            ["family_expires_at"],
            unique=False,
        )
        batch_op.create_check_constraint(
            op.f("ck_refresh_tokens_refresh_token_expires_after_created"),
            "expires_at > created_at",
        )
        batch_op.create_check_constraint(
            op.f("ck_refresh_tokens_refresh_token_family_covers_expiry"),
            "family_expires_at >= expires_at",
        )

    # Drop redundant single-column indexes strictly covered by composite index prefixes.
    op.drop_index(
        op.f("ix_organization_memberships_organization_id"),
        table_name="organization_memberships",
    )
    op.drop_index(op.f("ix_refresh_tokens_user_id"), table_name="refresh_tokens")
    op.drop_index(op.f("ix_refresh_tokens_family_id"), table_name="refresh_tokens")
    op.drop_index(
        op.f("ix_organization_invitations_organization_id"),
        table_name="organization_invitations",
    )


def downgrade() -> None:
    op.create_index(
        op.f("ix_organization_invitations_organization_id"),
        "organization_invitations",
        ["organization_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_refresh_tokens_family_id"),
        "refresh_tokens",
        ["family_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_refresh_tokens_user_id"),
        "refresh_tokens",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_organization_memberships_organization_id"),
        "organization_memberships",
        ["organization_id"],
        unique=False,
    )

    with op.batch_alter_table("refresh_tokens") as batch_op:
        batch_op.drop_constraint(
            op.f("ck_refresh_tokens_refresh_token_family_covers_expiry"),
            type_="check",
        )
        batch_op.drop_constraint(
            op.f("ck_refresh_tokens_refresh_token_expires_after_created"),
            type_="check",
        )
        batch_op.drop_index(op.f("ix_refresh_tokens_family_expires_at"))
        batch_op.drop_column("family_expires_at")

    with op.batch_alter_table("users") as batch_op:
        batch_op.drop_constraint(op.f("ck_users_lowercase_user_email"), type_="check")
