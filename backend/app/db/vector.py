"""pgvector type/operator-class qualification, derived from the live database.

Supabase installs the ``vector`` extension in the ``extensions`` schema; a
plain local PostgreSQL install usually puts it in ``public``. Hard-coding either
one breaks the other, and relying on ``search_path`` is fragile behind a pooler.
This module asks PostgreSQL where the extension actually lives and returns
fully-qualified SQL identifiers.

The lookup is cached per process; ``reset_cache()`` exists for tests and for a
long-lived process that may be pointed at a different database.

The ``<=>`` cosine-distance *operator* is schema-qualified too
(``OPERATOR("extensions".<=>)``). Qualifying only the operand type is not
enough: when pgvector lives in a schema that is not on the connection's
``search_path`` (the Supabase default for many roles), PostgreSQL reports
``operator does not exist: extensions.vector <=> extensions.vector``.
"""

from __future__ import annotations

import re
import threading
from typing import Any, Dict, Optional

from sqlalchemy import text

from app.db.session import get_engine

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
_cache: Optional[Dict[str, Any]] = None
_lock = threading.Lock()


def _quote(identifier: str) -> str:
    if not _SAFE_IDENTIFIER.match(identifier):
        raise RuntimeError(f"Unsafe SQL identifier from database catalog: {identifier!r}")
    return f'"{identifier}"'


def vector_info(force_refresh: bool = False) -> Dict[str, Any]:
    """Return ``{schema, version, type_sql, cosine_ops_sql}``.

    Raises ``RuntimeError`` with an actionable message when pgvector is absent.
    """
    global _cache
    if _cache is not None and not force_refresh:
        return _cache

    with _lock:
        if _cache is not None and not force_refresh:
            return _cache
        with get_engine().connect() as connection:
            row = connection.execute(
                text(
                    "SELECT e.extversion, n.nspname "
                    "FROM pg_extension e "
                    "JOIN pg_namespace n ON n.oid = e.extnamespace "
                    "WHERE e.extname = 'vector'"
                )
            ).first()
        if row is None:
            raise RuntimeError(
                "The pgvector extension is not installed in the configured "
                "database. Run `python supabase/setup.py` (Supabase: enable the "
                "'vector' extension) and retry."
            )
        version, schema = str(row[0]), str(row[1])
        _cache = {
            "schema": schema,
            "version": version,
            "type_sql": f"{_quote(schema)}.{_quote('vector')}",
            "cosine_ops_sql": f"{_quote(schema)}.{_quote('vector_cosine_ops')}",
        }
        return _cache


def vector_type_sql(force_refresh: bool = False) -> str:
    return str(vector_info(force_refresh)["type_sql"])


def vector_cosine_ops_sql(force_refresh: bool = False) -> str:
    return str(vector_info(force_refresh)["cosine_ops_sql"])


def vector_cast(parameter: str, force_refresh: bool = False) -> str:
    """``CAST(:param AS "<schema>"."vector")`` for a raw ``text()`` query."""
    return f"CAST(:{parameter} AS {vector_type_sql(force_refresh)})"


def cosine_operator_sql(force_refresh: bool = False) -> str:
    """Schema-qualified ``<=>`` operator, independent of ``search_path``."""
    schema = str(vector_info(force_refresh)["schema"])
    return f"OPERATOR({_quote(schema)}.<=>)"


def cosine_distance_sql(
    column: str, parameter: str, force_refresh: bool = False
) -> str:
    """``<column> OPERATOR("<schema>".<=>) CAST(:param AS <vector>)``."""
    return (
        f"{column} {cosine_operator_sql(force_refresh)} "
        f"{vector_cast(parameter, force_refresh)}"
    )


def embedding_dimension() -> Optional[int]:
    """Read ``video_frames.embedding``'s declared dimension from the catalog."""
    with get_engine().connect() as connection:
        value = connection.execute(
            text(
                "SELECT a.atttypmod FROM pg_attribute a "
                "JOIN pg_class c ON c.oid = a.attrelid "
                "JOIN pg_namespace n ON n.oid = c.relnamespace "
                "WHERE c.relname = 'video_frames' AND a.attname = 'embedding' "
                "AND n.nspname = current_schema() AND NOT a.attisdropped"
            )
        ).scalar()
    # pgvector stores the dimension directly in atttypmod (1152 -> 1152).
    return int(value) if value and int(value) > 0 else None


def reset_cache() -> None:
    global _cache
    with _lock:
        _cache = None
