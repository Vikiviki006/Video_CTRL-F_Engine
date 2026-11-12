"""Lazy database engine and request-scoped sessions.

One engine, one sessionmaker, created on first use from the shared
:mod:`app.core.config` settings. Nothing connects at import time, so importing
the FastAPI app (or running a pure-logic unit test) never requires a database.

Pool sizing is deliberately small: Supabase's pooler and free-tier Postgres
limit the number of concurrent connections. ``pool_pre_ping`` discards dead
connections (paused projects, pooler recycling) before use, and
``pool_recycle`` keeps connections well under the pooler's idle timeout.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import get_settings, redact_database_url

Base = declarative_base()

_engine: Optional[Engine] = None
_sessionmaker: Optional[sessionmaker] = None
# Reentrant: get_sessionmaker() holds this lock and then calls get_engine(),
# which acquires it again. A plain Lock deadlocks here and stalls startup.
_lock = threading.RLock()


def get_engine() -> Engine:
    """Return the process-wide engine, creating it on first use.

    Raises ``RuntimeError`` (secret-free) when no database is configured or the
    URL is invalid. It never falls back to a different database.
    """
    global _engine
    if _engine is not None:
        return _engine

    with _lock:
        if _engine is not None:
            return _engine
        settings = get_settings()
        try:
            url = settings.effective_database_url
        except RuntimeError:
            raise
        try:
            _engine = create_engine(
                url,
                pool_pre_ping=True,
                # Supabase pooler connections are a limited shared resource.
                pool_size=3,
                max_overflow=2,
                pool_timeout=30,
                pool_recycle=300,
                connect_args={"application_name": "videoctrl-f"},
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not create the database engine: "
                f"{redact_database_url(exc)}"
            ) from None
        return _engine


def get_sessionmaker() -> sessionmaker:
    global _sessionmaker
    if _sessionmaker is None:
        # ``_lock`` is a plain (non-reentrant) threading.Lock, so the engine
        # must be created *before* it is taken: get_engine() acquires the same
        # lock, and nesting the calls would deadlock the thread forever.
        engine = get_engine()
        with _lock:
            if _sessionmaker is None:
                _sessionmaker = sessionmaker(
                    autocommit=False,
                    autoflush=False,
                    expire_on_commit=False,
                    bind=engine,
                )
    return _sessionmaker


class _LazySessionLocal:
    """A callable that behaves like ``sessionmaker`` but connects lazily.

    Existing call sites use ``SessionLocal()``; keeping that spelling avoids
    touching background-task and experiment code.
    """

    def __call__(self, **kwargs: Any):
        return get_sessionmaker()(**kwargs)

    def __getattr__(self, name: str):
        return getattr(get_sessionmaker(), name)


SessionLocal = _LazySessionLocal()


def get_db():
    """FastAPI dependency: one session per request, always closed."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def database_health() -> Dict[str, Any]:
    """``SELECT 1`` plus the secret-free connection report.

    Raises the original (redacted) error when the database is unreachable.
    """
    settings = get_settings()
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as exc:
        raise RuntimeError(redact_database_url(exc)) from None
    return settings.safe_database_report()


def reset_engine() -> None:
    """Dispose and forget the engine (tests / explicit reconfiguration only)."""
    global _engine, _sessionmaker
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _sessionmaker = None
