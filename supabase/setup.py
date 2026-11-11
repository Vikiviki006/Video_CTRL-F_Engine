"""Create and verify the VideoCtrl-F schema (Supabase or local PostgreSQL).

Usage
-----
    python supabase/setup.py                 # apply setup.sql (idempotent)
    python supabase/setup.py --verify        # read-only PASS/FAIL report
    python supabase/setup.py --sql           # print the rendered SQL
    python supabase/setup.py --enable-rls    # additionally enable RLS (opt-in)

The connection string comes from ``SUPABASE_DB_URL`` (preferred) or
``DATABASE_URL`` through the single shared configured in
``backend/app/core/config.py``. There is no implicit localhost fallback.

The pgvector schema is discovered from ``pg_extension.extnamespace``; the
``__VECTOR_SCHEMA__`` token in setup.sql is replaced with it, so the script works
both on Supabase (``extensions``) and on a plain local install (``public``).

Exit codes: 0 all checks passed, 1 one or more checks failed, 2 configuration
error (no database URL / invalid URL).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import NullPool

from config import settings
from app.core.config import redact_database_url

SQL_FILE = PROJECT_ROOT / "supabase" / "setup.sql"
ALEMBIC_REVISION = "0001_graph_layer"

REQUIRED_TABLES = ("videos", "video_frames", "graph_nodes", "graph_edges")

# (table, column, information_schema data_type). 'USER-DEFINED' is used by
# PostgreSQL for extension types, including pgvector's `vector`.
EXPECTED_COLUMNS: Dict[str, Dict[str, str]] = {
    "videos": {
        "id": "uuid",
        "filename": "character varying",
        "original_filename": "character varying",
        "path": "character varying",
        "duration_seconds": "double precision",
        "fps": "double precision",
        "frame_count": "integer",
        "status": "character varying",
        "error_message": "text",
        "created_at": "timestamp with time zone",
    },
    "video_frames": {
        "id": "uuid",
        "video_id": "uuid",
        "timestamp_seconds": "double precision",
        "frame_number": "integer",
        "thumbnail_path": "character varying",
        "embedding": "USER-DEFINED",
        "created_at": "timestamp with time zone",
    },
    "graph_nodes": {
        "id": "uuid",
        "video_id": "uuid",
        "node_type": "character varying",
        "entity_key": "character varying",
        "label": "character varying",
        "description": "text",
        "timestamp_start": "double precision",
        "timestamp_end": "double precision",
        "frame_id": "uuid",
        "confidence": "double precision",
        "metadata": "jsonb",
        "created_at": "timestamp with time zone",
    },
    "graph_edges": {
        "id": "uuid",
        "source_node_id": "uuid",
        "target_node_id": "uuid",
        "relationship": "character varying",
        "weight": "double precision",
        "confidence": "double precision",
        "timestamp_start": "double precision",
        "timestamp_end": "double precision",
        "metadata": "jsonb",
        "created_at": "timestamp with time zone",
    },
}

# (child table, child column, parent table, parent column)
EXPECTED_FKS: Sequence[Tuple[str, str, str, str]] = (
    ("video_frames", "video_id", "videos", "id"),
    ("graph_nodes", "video_id", "videos", "id"),
    ("graph_nodes", "frame_id", "video_frames", "id"),
    ("graph_edges", "source_node_id", "graph_nodes", "id"),
    ("graph_edges", "target_node_id", "graph_nodes", "id"),
)

REQUIRED_INDEXES = (
    "idx_video_frames_video_id",
    "idx_video_frames_video_timestamp",
    "idx_video_frames_embedding",
    "ix_graph_nodes_video_id",
    "ix_graph_nodes_node_type",
    "ix_graph_nodes_frame_id",
    "idx_graph_nodes_video_type",
    "ix_graph_edges_source_node_id",
    "ix_graph_edges_target_node_id",
    "ix_graph_edges_relationship",
    "idx_graph_edges_source_relationship",
    "idx_graph_edges_target_relationship",
)


class Check:
    def __init__(self, name: str, ok: bool, detail: str = "") -> None:
        self.name = name
        self.ok = ok
        self.detail = detail


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------


def database_url() -> str:
    try:
        return settings.effective_database_url
    except RuntimeError as exc:
        raise SystemExit(f"[FAIL] {exc}") from None


def make_engine(url: Optional[str] = None):
    return create_engine(
        url or database_url(),
        poolclass=NullPool,
        connect_args={"connect_timeout": 10, "application_name": "videoctrl-f-setup"},
    )


def connection_hint(error: Exception) -> str:
    """Actionable, secret-free advice for the common failures."""
    message = str(getattr(error, "orig", error)).lower()
    if "password authentication failed" in message:
        return (
            "Credentials were rejected. Check the user/password in the URL, and "
            "percent-encode special characters in the password "
            "('@' -> %40, '#' -> %23, '/' -> %2F, '?' -> %3F, '%' -> %25)."
        )
    if "could not translate host name" in message or "no such host" in message:
        return (
            "The host did not resolve. Supabase's direct host "
            "(db.<ref>.supabase.co) is IPv6-only; use the Session pooler URI "
            "(<region>.pooler.supabase.com:5432, user postgres.<ref>)."
        )
    if "tenant or user not found" in message:
        return (
            "The pooler does not know this project. The username must be "
            "'postgres.<project-ref>' and the host must be the pooler for the "
            "project's region."
        )
    if "timeout" in message or "timed out" in message:
        return (
            "Timed out. Unpause the Supabase project (free projects pause when "
            "idle), or check that the server is running and reachable."
        )
    if "ssl" in message:
        return "SSL is required by Supabase: use ?sslmode=require in the URL."
    return ""


def connect_or_fail() -> Connection:
    try:
        engine = make_engine()
        return engine.connect()
    except OperationalError as error:
        hint = connection_hint(error)
        details = f"\n      {hint}" if hint else ""
        print("[FAIL] could not connect to the configured database")
        try:
            print(settings.format_database_report())
        except Exception:
            pass
        print(f"      {redact_database_url(getattr(error, 'orig', error))}{details}")
        raise SystemExit(1) from None


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def vector_extension(connection: Connection) -> Optional[Tuple[str, str]]:
    row = connection.execute(
        text(
            "SELECT e.extversion, n.nspname "
            "FROM pg_extension e "
            "JOIN pg_namespace n ON n.oid = e.extnamespace "
            "WHERE e.extname = 'vector'"
        )
    ).first()
    return (str(row[0]), str(row[1])) if row else None


def ensure_vector_extension(connection: Connection) -> Tuple[str, str]:
    """Create the extension if absent, then return ``(version, schema)``."""
    existing = vector_extension(connection)
    if existing:
        return existing

    has_extensions_schema = bool(
        connection.execute(
            text("SELECT 1 FROM pg_namespace WHERE nspname = 'extensions'")
        ).first()
    )
    if has_extensions_schema:
        statement = "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions"
    else:
        statement = "CREATE EXTENSION IF NOT EXISTS vector"

    try:
        connection.execute(text(statement))
    except Exception as exc:  # permissions, unavailable extension, ...
        raise SystemExit(
            "[FAIL] pgvector is not installed and could not be created.\n"
            "       Supabase: Database -> Extensions -> enable 'vector'.\n"
            "       Local PostgreSQL: install the pgvector package for your "
            "server version, then retry.\n"
            f"       {redact_database_url(exc)}"
        ) from None

    existing = vector_extension(connection)
    if not existing:
        raise SystemExit("[FAIL] CREATE EXTENSION vector succeeded but the extension is not visible")
    return existing


def render_sql(vector_schema: str) -> str:
    return SQL_FILE.read_text(encoding="utf-8").replace(
        "__VECTOR_SCHEMA__", f'"{vector_schema}"'
    )


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def stamp_alembic(connection: Connection, *, applied: bool) -> str:
    """Stamp 0001 only when the live schema actually matches it.

    ``applied`` is true right after this script created the tables, so the
    schema is known to match. For an existing database the caller must have
    verified the tables/columns first.
    """
    table_exists = bool(
        connection.execute(
            text(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name = 'alembic_version'"
            )
        ).first()
    )
    if not table_exists:
        return "alembic_version table is missing; not stamped"

    rows = [str(r[0]) for r in connection.execute(text("SELECT version_num FROM alembic_version"))]
    if not rows:
        if applied:
            connection.execute(
                text(
                    "INSERT INTO alembic_version (version_num) VALUES (:v) "
                    "ON CONFLICT (version_num) DO NOTHING"
                ),
                {"v": ALEMBIC_REVISION},
            )
            return f"stamped {ALEMBIC_REVISION}"
        return "alembic_version is empty (run setup.py once the schema matches)"
    if ALEMBIC_REVISION in rows:
        return f"already at {ALEMBIC_REVISION}"
    return f"existing revision {', '.join(rows)} left unchanged"


def apply_schema(enable_rls: bool = False) -> bool:
    print("[..] using:")
    print(settings.format_database_report())
    print()

    engine = make_engine()
    try:
        with engine.begin() as connection:
            version, schema = ensure_vector_extension(connection)
            print(f"[OK] pgvector {version} installed in schema '{schema}'")

            sql = render_sql(schema)
            if enable_rls:
                sql += (
                    "\n\n-- Opt-in RLS (no policies: the privileged owner role "
                    "used by the backend bypasses RLS)\n"
                    "ALTER TABLE videos ENABLE ROW LEVEL SECURITY;\n"
                    "ALTER TABLE video_frames ENABLE ROW LEVEL SECURITY;\n"
                    "ALTER TABLE graph_nodes ENABLE ROW LEVEL SECURITY;\n"
                    "ALTER TABLE graph_edges ENABLE ROW LEVEL SECURITY;\n"
                )
                print(
                    "[WARN] --enable-rls requested: RLS will be enabled with no "
                    "policies. The backend's owner role still has full access; "
                    "the Supabase Data API will deny public access."
                )

            # exec_driver_sql sends the multi-statement script through psycopg2
            # as one command. DDL is transactional in PostgreSQL, so a failure
            # rolls the whole run back.
            connection.exec_driver_sql(sql)
            print("[OK] applied supabase/setup.sql (all statements are idempotent)")

            message = stamp_alembic(connection, applied=True)
            print(f"[OK] alembic: {message}")
    except SystemExit:
        raise
    except OperationalError as error:
        hint = connection_hint(error)
        print(f"[FAIL] {redact_database_url(getattr(error, 'orig', error))}")
        if hint:
            print(f"      {hint}")
        return False
    except Exception as error:
        print(f"[FAIL] schema application failed: {redact_database_url(error)}")
        return False
    finally:
        engine.dispose()

    print()
    return verify()


# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------


def _columns_by_table(connection: Connection) -> Dict[str, Dict[str, Tuple[str, str]]]:
    rows = connection.execute(
        text(
            "SELECT table_name, column_name, data_type, udt_name "
            "FROM information_schema.columns "
            "WHERE table_schema = 'public'"
        )
    ).fetchall()
    result: Dict[str, Dict[str, Tuple[str, str]]] = {}
    for table, column, data_type, udt_name in rows:
        result.setdefault(str(table), {})[str(column)] = (str(data_type), str(udt_name))
    return result


def check_schema(connection: Connection) -> List[Check]:
    checks: List[Check] = []

    # --- extension ---
    extension = vector_extension(connection)
    if extension is None:
        checks.append(Check("pgvector extension", False, "not installed"))
        return checks  # everything below depends on it
    version, schema = extension
    checks.append(Check("pgvector extension", True, f"version {version}, schema {schema}"))

    # --- tables ---
    tables = {
        str(row[0])
        for row in connection.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public'"
            )
        )
    }
    missing = [t for t in REQUIRED_TABLES if t not in tables]
    checks.append(
        Check(
            "required tables",
            not missing,
            "all present" if not missing else f"missing: {', '.join(missing)}",
        )
    )

    # --- columns and types ---
    columns = _columns_by_table(connection)
    for table, expected in EXPECTED_COLUMNS.items():
        problems: List[str] = []
        actual = columns.get(table, {})
        for column, expected_type in expected.items():
            if column not in actual:
                problems.append(f"{column}: missing")
                continue
            data_type, udt_name = actual[column]
            if table == "video_frames" and column == "embedding":
                if udt_name != "vector":
                    problems.append(f"embedding: type {udt_name}, expected vector")
            elif data_type != expected_type:
                problems.append(f"{column}: {data_type}, expected {expected_type}")
        checks.append(
            Check(
                f"{table} columns/types",
                not problems,
                "all match" if not problems else "; ".join(problems),
            )
        )

    # --- embedding dimension ---
    atttypmod = connection.execute(
        text(
            "SELECT a.atttypmod FROM pg_attribute a "
            "JOIN pg_class c ON c.oid = a.attrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE c.relname = 'video_frames' AND a.attname = 'embedding' "
            "AND n.nspname = 'public' AND NOT a.attisdropped"
        )
    ).scalar()
    dimension = int(atttypmod) if atttypmod and int(atttypmod) > 0 else None
    checks.append(
        Check(
            "embedding dimension = 1152",
            dimension == 1152,
            f"found {dimension}" if dimension else "column missing or untyped",
        )
    )

    # --- HNSW cosine index ---
    hnsw_rows = connection.execute(
        text(
            "SELECT i.relname, am.amname, opc.opcname "
            "FROM pg_index x "
            "JOIN pg_class i ON i.oid = x.indexrelid "
            "JOIN pg_class t ON t.oid = x.indrelid "
            "JOIN pg_am am ON am.oid = i.relam "
            "JOIN pg_opclass opc ON opc.oid = x.indclass[0] "
            "WHERE t.relname = 'video_frames'"
        )
    ).fetchall()
    hnsw = [row for row in hnsw_rows if str(row[1]) == "hnsw" and str(row[2]) == "vector_cosine_ops"]
    checks.append(
        Check(
            "HNSW cosine index",
            bool(hnsw),
            f"{hnsw[0][0]} using hnsw + vector_cosine_ops"
            if hnsw
            else "no hnsw index with vector_cosine_ops on video_frames.embedding",
        )
    )

    # --- named indexes ---
    index_names = {
        str(row[0])
        for row in connection.execute(
            text("SELECT indexname FROM pg_indexes WHERE schemaname = 'public'")
        )
    }
    missing_indexes = [name for name in REQUIRED_INDEXES if name not in index_names]
    checks.append(
        Check(
            "graph + frame indexes",
            not missing_indexes,
            "all present" if not missing_indexes else f"missing: {', '.join(missing_indexes)}",
        )
    )

    # --- foreign keys with ON DELETE CASCADE ---
    fk_rows = connection.execute(
        text(
            "SELECT conrelid::regclass::text, a.attname, "
            "confrelid::regclass::text, af.attname, c.confdeltype "
            "FROM pg_constraint c "
            "JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY (c.conkey) "
            "JOIN pg_attribute af ON af.attrelid = c.confrelid AND af.attnum = ANY (c.confkey) "
            "WHERE c.contype = 'f'"
        )
    ).fetchall()
    fks = {
        (str(row[0]).split(".")[-1].strip('"'), str(row[1]), str(row[2]).split(".")[-1].strip('"'), str(row[3]), str(row[4]))
        for row in fk_rows
    }
    fk_problems: List[str] = []
    for child, child_column, parent, parent_column in EXPECTED_FKS:
        matches = [fk for fk in fks if fk[0] == child and fk[1] == child_column and fk[2] == parent and fk[3] == parent_column]
        if not matches:
            fk_problems.append(f"{child}.{child_column} -> {parent}.{parent_column}: missing")
        elif not any(fk[4] == "c" for fk in matches):
            fk_problems.append(f"{child}.{child_column} -> {parent}.{parent_column}: not ON DELETE CASCADE")
    checks.append(
        Check(
            "foreign keys with cascade",
            not fk_problems,
            "all present and cascading" if not fk_problems else "; ".join(fk_problems),
        )
    )

    # --- alembic version ---
    if "alembic_version" not in tables:
        checks.append(Check("alembic version", False, "alembic_version table is missing"))
    else:
        revisions = [
            str(row[0])
            for row in connection.execute(text("SELECT version_num FROM alembic_version"))
        ]
        checks.append(
            Check(
                "alembic version",
                revisions == [ALEMBIC_REVISION] or ALEMBIC_REVISION in revisions,
                f"found {revisions or 'none'}, expected {ALEMBIC_REVISION}",
            )
        )

    # --- pgvector round-trip (rolled back) ---
    checks.append(check_vector_roundtrip(connection, schema))

    # --- RLS posture (informational) ---
    rls = connection.execute(
        text(
            "SELECT relname, relrowsecurity FROM pg_class "
            "WHERE relname IN ('videos','video_frames','graph_nodes','graph_edges') "
            "AND relkind = 'r'"
        )
    ).fetchall()
    enabled = sorted(str(row[0]) for row in rls if row[1])
    checks.append(
        Check(
            "RLS posture (informational)",
            True,
            ("enabled on: " + ", ".join(enabled)) if enabled else "disabled on all tables (owner-only backend)",
        )
    )

    return checks


def check_vector_roundtrip(connection: Connection, schema: str) -> Check:
    """Insert and query a 1152-dim vector inside a transaction that rolls back."""
    quoted_schema = '"' + schema.replace('"', '""') + '"'
    vector_type = f"{quoted_schema}.\"vector\""
    cosine_operator = f"OPERATOR({quoted_schema}.<=>)"
    values = "[" + ",".join(["0.01"] * 1152) + "]"
    # Prior SELECTs started an implicit read transaction; close it so this
    # probe can own its transaction and roll it back explicitly.
    connection.rollback()
    transaction = connection.begin()
    try:
        connection.execute(
            text(
                "CREATE TEMP TABLE _vc_vector_probe (embedding "
                f"{vector_type}(1152)) ON COMMIT DROP"
            )
        )
        connection.execute(
            text(
                "INSERT INTO _vc_vector_probe (embedding) "
                f"VALUES (CAST(:v AS {vector_type}))"
            ),
            {"v": values},
        )
        distance = connection.execute(
            text(
                "SELECT embedding "
                f"{cosine_operator} CAST(:v AS {vector_type}) AS d "
                "FROM _vc_vector_probe"
            ),
            {"v": values},
        ).scalar()
        ok = distance is not None and abs(float(distance)) < 1e-6
        return Check("pgvector cosine round-trip (rolled back)", ok, f"self-distance={distance}")
    except Exception as exc:
        return Check(
            "pgvector cosine round-trip (rolled back)",
            False,
            redact_database_url(exc),
        )
    finally:
        transaction.rollback()


def verify() -> bool:
    print("[..] verification target:")
    print(settings.format_database_report())
    print()

    engine = make_engine()
    checks: List[Check] = []
    try:
        with engine.connect() as connection:
            server_version = connection.execute(text("SHOW server_version")).scalar()
            current_database = connection.execute(text("SELECT current_database()")).scalar()
            checks.append(
                Check(
                    "database connectivity",
                    True,
                    f"PostgreSQL {server_version}, database {current_database}",
                )
            )
            checks.extend(check_schema(connection))
    except OperationalError as error:
        hint = connection_hint(error)
        checks.append(
            Check(
                "database connectivity",
                False,
                redact_database_url(getattr(error, "orig", error)) + (f" ({hint})" if hint else ""),
            )
        )
    except SystemExit:
        raise
    except Exception as error:
        checks.append(Check("verification", False, redact_database_url(error)))
    finally:
        engine.dispose()

    print()
    width = max(len(check.name) for check in checks) if checks else 10
    for check in checks:
        status = "PASS" if check.ok else "FAIL"
        print(f"[{status}] {check.name.ljust(width)}  {check.detail}")

    failures = [check for check in checks if not check.ok]
    print()
    if failures:
        print(f"VERIFY: {len(failures)} check(s) FAILED")
        return False
    print(f"VERIFY: all {len(checks)} checks PASSED")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def print_sql() -> int:
    schema = "public"
    try:
        engine = make_engine()
        try:
            with engine.connect() as connection:
                extension = vector_extension(connection)
                if extension:
                    schema = extension[1]
                else:
                    print(
                        "[WARN] pgvector is not installed; rendering with schema "
                        "'public'",
                        file=sys.stderr,
                    )
        finally:
            engine.dispose()
    except Exception as error:
        print(
            "[WARN] could not reach the database; rendering with schema 'public' "
            f"({redact_database_url(error)})",
            file=sys.stderr,
        )
    print(render_sql(schema))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="read-only verification")
    parser.add_argument("--sql", action="store_true", help="print rendered SQL and exit")
    parser.add_argument(
        "--enable-rls",
        action="store_true",
        help="also enable RLS with no policies (opt-in; see supabase/README.md)",
    )
    args = parser.parse_args()

    if args.sql:
        return print_sql()
    try:
        if args.verify:
            return 0 if verify() else 1
        return 0 if apply_schema(enable_rls=args.enable_rls) else 1
    except RuntimeError as error:
        print(f"[FAIL] {redact_database_url(error)}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
