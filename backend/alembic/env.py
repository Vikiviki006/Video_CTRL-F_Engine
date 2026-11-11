"""Alembic environment for VideoCtrl-F.

Why Alembic was introduced
--------------------------
Before this, the schema lived entirely in ``app/db/init.sql``, which only ever
runs against a completely empty database. ``CREATE TABLE IF NOT EXISTS`` cannot
add a table to a database that already exists, so there was no mechanism at all
for evolving the schema of a running deployment.

``init.sql`` is kept for a fresh local database. Alembic is the *upgrade* path,
and it is additive: the only revision in this directory creates ``graph_nodes``
and ``graph_edges``. No revision alters ``videos`` or ``video_frames``.

For a fresh Supabase project use ``supabase/setup.sql`` (which stamps this
revision) or run ``alembic upgrade head`` after the base tables exist.

Usage
-----
    cd backend
    alembic upgrade head                # apply
    alembic downgrade -1                # roll back (drops only graph tables)
    alembic revision --autogenerate -m "..."

The database URL comes from ``app.core.config`` (and therefore from ``.env``),
so there is no second place to configure the database.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from app.core.config import get_settings
from app.db.session import Base

# Importing app.models registers every table on Base.metadata, which is what
# makes --autogenerate able to see the graph tables. The explicit import is
# required: without it Base.metadata would only contain whatever happened to be
# imported first.
import app.models  # noqa: F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

try:
    # effective_database_url is the single precedence rule:
    # SUPABASE_DB_URL -> DATABASE_URL -> loud error. Never DATABASE_URL alone,
    # which used to make `alembic upgrade head` migrate the local database while
    # the application talked to Supabase.
    _database_url = get_settings().effective_database_url
except RuntimeError as exc:
    raise SystemExit(f"Alembic cannot start: {exc}") from None

# configparser treats '%' as interpolation syntax; URL-encoded passwords contain
# it. Escape it for the ini layer only.
config.set_main_option("sqlalchemy.url", _database_url.replace("%", "%%"))

def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting. Used by ``alembic upgrade --sql``."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live connection."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
            compare_server_default=True,
            render_as_batch=False,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
