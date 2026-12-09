"""Single source of truth for every environment-dependent value.

Design rules (enforced here, not by convention):

1. **The repository-root ``.env`` is the only env file read.** It is resolved
   from ``__file__``, never from the current working directory, so the backend,
   Alembic, ``supabase/setup.py`` and the Streamlit UI agree no matter where
   they are started from.
2. **One database URL precedence:** ``SUPABASE_DB_URL`` -> ``DATABASE_URL`` ->
   a loud, actionable error. There is deliberately **no** implicit
   ``localhost`` default: a missing credential must never silently send data to
   a different database.
3. URLs are parsed with :func:`sqlalchemy.engine.make_url` (never string
   splitting), the driver is normalised to ``postgresql+psycopg2``, passwords
   with special characters are preserved, and non-local hosts get
   ``sslmode=require`` unless a stricter mode is already set.
4. Relative runtime paths are resolved against the repository, not the CWD, so
   media, thumbnails, clips and the Hugging Face cache land in one place.

Nothing in this module prints a password. Use :func:`redact_database_url` (or
``Settings.safe_database_report``) when surfacing configuration.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from pydantic_settings import BaseSettings
from sqlalchemy.engine import URL, make_url

# huggingface_hub's xet transfer backend stalls on some networks/CDN routes and
# then blocks the model load forever (observed: HEAD succeeds, body never
# arrives). The plain HTTP path works and resumes fine, so it is forced here
# before transformers/huggingface_hub can be imported anywhere. An explicit
# environment value still wins.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# backend/app/core/config.py -> core -> app -> backend -> repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = PROJECT_ROOT / "backend"
ENV_FILE = PROJECT_ROOT / ".env"

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", ""}
_SECRET_URL_RE = re.compile(
    r"(?P<scheme>postgres(?:ql)?(?:\+[A-Za-z0-9_]+)?://)"
    r"(?P<user>[^:/@\s]+)(?::(?P<password>[^@\s]*))?"
    r"(?P<rest>@[^\s]+)?",
    re.IGNORECASE,
)


def redact_database_url(value: object) -> str:
    """Return ``value`` with any database password replaced by ``***``.

    Used for exception messages, logs and verification output. It is a
    belt-and-braces helper: callers should also use
    ``make_url(...).render_as_string(hide_password=True)``.
    """
    text = "" if value is None else str(value)

    def _replace(match: re.Match) -> str:
        scheme = match.group("scheme")
        user = match.group("user")
        rest = match.group("rest") or ""
        if match.group("password") is None:
            return f"{scheme}{user}{rest}"
        return f"{scheme}{user}:***{rest}"

    return _SECRET_URL_RE.sub(_replace, text)


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


# ---------------------------------------------------------------------------
# URL validation / normalisation
# ---------------------------------------------------------------------------


def _normalise_database_url(raw: str, *, source: str) -> str:
    """Validate and normalise a PostgreSQL URL.

    Raises ``RuntimeError`` with a secret-free message when the URL is unusable.
    The returned string always uses the ``postgresql+psycopg2`` driver and, for
    non-local hosts, carries ``sslmode=require`` (or a stricter mode).
    """
    value = (raw or "").strip()
    if not value:
        raise RuntimeError(f"{source} is empty")

    try:
        url: URL = make_url(value)
    except Exception as exc:  # SQLAlchemy raises several argument errors
        raise RuntimeError(
            f"{source} is not a valid database URL ({type(exc).__name__}). "
            "Expected postgresql://user:password@host:5432/database. "
            "Percent-encode special characters in the password "
            "('@' -> %40, '#' -> %23, '/' -> %2F, '?' -> %3F, '%' -> %25)."
        ) from None

    if not url.drivername.startswith("postgres"):
        raise RuntimeError(
            f"{source} must be a PostgreSQL URL; got driver "
            f"'{url.drivername.split('+')[0]}'."
        )

    host = (url.host or "").strip()
    if not host:
        raise RuntimeError(f"{source} has no host.")
    if "@" in host:
        # e.g. postgres:pa@ss@host:5432/db -> the password was not encoded.
        raise RuntimeError(
            f"{source} is mis-parsed: the host field contains '@', which means "
            "the password has an unescaped special character. Percent-encode "
            "it in .env ('@' -> %40, '#' -> %23, '/' -> %2F, '?' -> %3F, "
            "'%' -> %25)."
        )

    if not (url.database or "").strip():
        raise RuntimeError(f"{source} has no database name (usually 'postgres').")

    # Normalise the driver without touching the (already validated) credentials.
    url = url.set(drivername="postgresql+psycopg2")

    query = dict(url.query)
    is_local = host.lower().split(":")[0] in _LOCAL_HOSTS
    sslmode = str(query.get("sslmode", "")).lower()
    if is_local:
        if sslmode == "disable":
            query.pop("sslmode", None)
    else:
        if sslmode in {"", "disable", "allow", "prefer"}:
            query["sslmode"] = "require"
        elif sslmode not in {"require", "verify-ca", "verify-full"}:
            raise RuntimeError(
                f"{source} has an unsupported sslmode '{sslmode}'. Use "
                "require, verify-ca or verify-full for a hosted database."
            )
    # A short connect timeout keeps a paused/pooler-misconfigured project from
    # hanging a request for minutes; callers may still override it.
    query.setdefault("connect_timeout", "10")
    url = url.set(query=query)
    return url.render_as_string(hide_password=False)


def _database_mode(host: str, port: Optional[int]) -> str:
    host = (host or "").lower()
    if host in _LOCAL_HOSTS:
        return "local"
    if host.endswith(".supabase.co") and host.startswith("db."):
        return "direct"
    if host.endswith(".pooler.supabase.com"):
        return "transaction pooler" if port == 6543 else "session pooler"
    return "direct"


def _database_provider(host: str) -> str:
    host = (host or "").lower()
    if "supabase.co" in host or "supabase.com" in host:
        return "Supabase"
    if host in _LOCAL_HOSTS:
        return "Local PostgreSQL"
    return "PostgreSQL"


class Settings(BaseSettings):
    # NOTE: DATABASE_URL intentionally has no default. A missing database is an
    # error, not an invitation to connect to localhost.
    DATABASE_URL: str = ""
    MODEL_NAME: str = "google/siglip2-so400m-patch14-384"
    MEDIA_ROOT: str = "./data/media"
    FRAME_ROOT: str = "./data/frames"
    CLIP_ROOT: str = "./data/clips"
    BATCH_SIZE: int = 8
    FRAME_DIFF_THRESHOLD: float = 0.08
    MIN_FRAME_INTERVAL_SECONDS: float = 0.5
    MAX_FRAME_INTERVAL_SECONDS: float = 3.0
    MAX_UPLOAD_MB: int = 2048
    TEMPORAL_GROUP_WINDOW: float = 3.0
    CORS_ORIGINS: str = "http://localhost:8501,http://127.0.0.1:8501"
    LOG_LEVEL: str = "INFO"
    # Relative to the repository root (the existing cache lives in
    # <repo>/data/models). Absolute paths are used verbatim.
    HF_HOME: str = "./data/models"

    # ------------------------------------------------------------------
    # Relational graph layer (Phase 1) and graph-aware retrieval (Phase 2).
    #
    # Everything below is ADDITIVE. No pre-existing field was renamed,
    # retyped, or given a different default, so the 14 original settings
    # keep their exact previous meaning and defaults.
    #
    # The four *_WEIGHT values are a convex combination only if they sum to
    # 1.0. They are not enforced to sum to 1; see `graph_ranking_service`
    # which normalises by their sum, so any non-negative set is valid and
    # the resulting score stays in [0, 1].
    # ------------------------------------------------------------------

    # Ranking weights. FinalScore = a*Vector + b*Graph + c*Temporal + d*Confidence
    VECTOR_WEIGHT: float = 0.65
    GRAPH_WEIGHT: float = 0.20
    TEMPORAL_WEIGHT: float = 0.10
    CONFIDENCE_WEIGHT: float = 0.05

    # Bounded graph expansion. Both are HARD caps: traversal stops at whichever
    # is reached first. There is no unbounded BFS/DFS anywhere in the codebase.
    GRAPH_MAX_DEPTH: int = 4
    GRAPH_MAX_NODES: int = 200
    GRAPH_MAX_NEIGHBOURS_PER_NODE: int = 10
    GRAPH_MAX_CANDIDATES: int = 60

    # An edge is only written when the measured cosine similarity between two
    # frame embeddings is >= this value. Default 0.80 is deliberately strict:
    # the point is high-precision SIMILAR_TO edges, not dense noise.
    GRAPH_SIMILARITY_THRESHOLD: float = 0.80

    # Temporal proximity scale (seconds) for the temporal scoring term.
    # Distinct from TEMPORAL_GROUP_WINDOW, which controls result de-duplication
    # in the existing /search path and has no scoring role.
    TEMPORAL_WINDOW_SECONDS: float = 5.0

    # Scene grouping: retained keyframes whose timestamps fall within this
    # window of each other are clustered into one SCENE node.
    GRAPH_SCENE_WINDOW_SECONDS: float = 3.0

    # Bound on the number of SIMILAR_TO edges written per frame (highest
    # measured similarity first). Prevents a dense similarity graph.
    GRAPH_SIMILAR_TOP_K: int = 5

    # Absolute safety cap on edges written for one video during one indexing
    # run. If exceeded the run logs a warning and truncates (deterministically,
    # by descending weight) rather than silently growing without bound.
    GRAPH_MAX_EDGES_PER_VIDEO: int = 20000

    # Multiplier applied to top_k when choosing how many vector candidates to
    # seed graph expansion from, mirroring the existing /search over-fetch.
    GRAPH_CANDIDATE_MULTIPLIER: int = 3

    # Internal coefficients of the GraphScore sub-terms. Exposed as settings
    # so the ablation study can vary them without code edits. They are
    # normalised by their sum at scoring time, so they need not sum to 1.
    GRAPH_DIRECT_COEFF: float = 0.40
    GRAPH_SCENE_COEFF: float = 0.25
    GRAPH_EDGE_CONF_COEFF: float = 0.20
    GRAPH_TEMPORAL_COEFF: float = 0.15

    # Master switch. When false, indexing builds frames and embeddings exactly
    # as before and writes no graph rows at all. Used by the evaluation
    # harness to produce a true vector-only condition.
    GRAPH_ENABLED: bool = True

    # Which concept/object/text extraction backend to use. Only "null" is
    # registered in this repository, because no detector, OCR engine, ASR
    # model or captioner exists here. See services/graph_extraction_service.py.
    # An unknown value is a hard error, never a silent fallback to "null".
    GRAPH_EXTRACTOR: str = "null"

    # ------------------------------------------------------------------
    # Streamlit UI and Supabase (added when Docker was retired)
    #
    # These values are read by the repository-level ``config`` package, which
    # both the Streamlit app and the Supabase setup scripts import. Keeping
    # them here means every component reads one .env file.
    # ------------------------------------------------------------------

    # Where the FastAPI backend is reachable. The Streamlit UI calls this.
    API_BASE_URL: str = "http://localhost:8000"

    # Supabase project connection details. Leave empty to use local PostgreSQL.
    # SUPABASE_DB_URL is the direct/pooler Postgres URI used by SQLAlchemy and
    # by supabase/setup.py; SUPABASE_URL is the project REST URL.
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    SUPABASE_DB_URL: str = ""
    SUPABASE_STORAGE_BUCKET: str = "videos"

    # Supabase's newer key format (2025+). Accepted as aliases for the legacy
    # JWT-style keys; see the *_key properties below. Never sent to the UI.
    SUPABASE_PUBLISHABLE_KEY: str = ""
    SUPABASE_SECRET_KEY: str = ""
    SUPABASE_JWKS_URL: str = ""

    # Streamlit
    STREAMLIT_PORT: int = 8501
    STREAMLIT_PAGE_TITLE: str = "VideoCtrl-F"

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------

    @property
    def effective_database_url(self) -> str:
        """Supabase when configured, otherwise the documented local fallback.

        Raises ``RuntimeError`` when neither is configured, or when the
        configured URL is invalid. There is no implicit default, and a
        configured-but-unreachable Supabase target is never replaced by local
        PostgreSQL.
        """
        supabase = (self.SUPABASE_DB_URL or "").strip()
        local = (self.DATABASE_URL or "").strip()
        if supabase:
            return _normalise_database_url(supabase, source="SUPABASE_DB_URL")
        if local:
            return _normalise_database_url(local, source="DATABASE_URL")
        raise RuntimeError(
            "No database is configured. Set SUPABASE_DB_URL (recommended) or "
            f"DATABASE_URL in {ENV_FILE}. There is no implicit localhost "
            "default: failing loudly avoids writing to the wrong database."
        )

    @property
    def database_target(self) -> URL:
        """Parsed effective URL (never rendered with the password)."""
        return make_url(self.effective_database_url)

    @property
    def database_provider(self) -> str:
        return _database_provider(self.database_target.host or "")

    @property
    def database_mode(self) -> str:
        url = self.database_target
        return _database_mode(url.host or "", url.port)

    @property
    def database_ssl_enabled(self) -> bool:
        query = dict(self.database_target.query)
        return str(query.get("sslmode", "")).lower() not in {"", "disable"}

    def safe_database_report(self) -> Dict[str, object]:
        """Configuration report safe to print or return over HTTP.

        Only provider, host, port, database name, connection mode and SSL are
        included. No user name, password, API key or full connection string.
        """
        url = self.database_target
        return {
            "provider": self.database_provider,
            "host": url.host,
            "port": url.port or 5432,
            "database": url.database,
            "mode": self.database_mode,
            "ssl": self.database_ssl_enabled,
        }

    def format_database_report(self) -> str:
        report = self.safe_database_report()
        ssl_text = "enabled" if report["ssl"] else "disabled"
        return (
            f"Database provider: {report['provider']}\n"
            f"Database host:     {report['host']}\n"
            f"Database name:     {report['database']}\n"
            f"Connection mode:   {report['mode']}\n"
            f"SSL:               {ssl_text}"
        )

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    @property
    def media_root_path(self) -> Path:
        return _resolve_path(self.MEDIA_ROOT, BACKEND_DIR)

    @property
    def frame_root_path(self) -> Path:
        return _resolve_path(self.FRAME_ROOT, BACKEND_DIR)

    @property
    def clip_root_path(self) -> Path:
        return _resolve_path(self.CLIP_ROOT, BACKEND_DIR)

    @property
    def hf_home_path(self) -> Path:
        # The model cache is a repository-level asset (see HOW_TO_RUN.md).
        return _resolve_path(self.HF_HOME, PROJECT_ROOT)

    # ------------------------------------------------------------------
    # Supabase keys (legacy + 2025 formats)
    # ------------------------------------------------------------------

    @property
    def supabase_anon_key(self) -> str:
        return self.SUPABASE_ANON_KEY or self.SUPABASE_PUBLISHABLE_KEY

    @property
    def supabase_service_role_key(self) -> str:
        return self.SUPABASE_SERVICE_ROLE_KEY or self.SUPABASE_SECRET_KEY

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def ranking_weights(self) -> dict:
        """The four ranking weights, keyed by the name used in the README formula.

        Returned as a dict so the scoring service and the evaluation harness
        read exactly one source of truth for these values.
        """
        return {
            "vector": self.VECTOR_WEIGHT,
            "graph": self.GRAPH_WEIGHT,
            "temporal": self.TEMPORAL_WEIGHT,
            "confidence": self.CONFIDENCE_WEIGHT,
        }

    class Config:
        # Absolute path resolved from __file__: independent of the CWD.
        env_file = str(ENV_FILE)
        env_file_encoding = "utf-8"
        case_sensitive = True
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
