"""Alembic migration environment reading settings dynamically from app config."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

import app.models  # noqa: F401  (register ORM models on metadata)
from app.core.config import get_settings
from app.db.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# PostgreSQL-only functional GIN indexes managed directly in migration 0006_rag_hybrid_fts
# so SQLite unit-test metadata remains dialect-portable.
_PG_ONLY_MANAGED_INDEXES = frozenset(
    {
        "ix_document_chunks_fts_simple",
        "ix_document_chunks_fts_english",
    }
)


def _include_object(obj, name, type_, reflected, compare_to):
    return not (type_ == "index" and reflected and name in _PG_ONLY_MANAGED_INDEXES)


def _get_database_url() -> str:
    configured = config.get_main_option("sqlalchemy.url")
    if configured:
        return configured
    settings = get_settings()
    if not settings.database_url:
        raise RuntimeError("NEXUS_DATABASE_URL must be set before running Alembic migrations.")
    return settings.database_url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        include_object=_include_object,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = _get_database_url()

    connectable = engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            include_object=_include_object,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
