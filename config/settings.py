"""Shared settings and constants for the whole repository.

Import this module rather than reading environment variables directly::

    from config import settings, ENDPOINTS, api_url

The backend's pydantic ``Settings`` object is the single owner of every
environment-dependent value (including the Supabase credentials). This module
only adds path helpers and URL helpers on top of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"

# Make ``app.*`` importable no matter which directory the caller started in.
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.constants import (  # noqa: E402
    ALLOWED_VIDEO_EXTENSIONS,
    API_PREFIX,
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    CLIPS_MEDIA_PREFIX,
    ENDPOINTS,
    FRAMES_MEDIA_PREFIX,
    MEDIA_PREFIX,
    NODE_TYPE_COLORS,
    NODE_TYPES,
    RELATIONSHIP_BASES,
    RELATIONSHIP_TYPES,
    SEARCH_MODES,
    VIDEOS_MEDIA_PREFIX,
)

settings = get_settings()

API_BASE_URL = settings.API_BASE_URL.rstrip("/")


def api_url(path: str) -> str:
    """Absolute URL for an API path (``path`` may be an endpoint or template)."""
    if path.startswith("http://") or path.startswith("https://"):
        return path
    return f"{API_BASE_URL}/{path.lstrip('/')}"


def media_url(path: str | None) -> str | None:
    """Absolute URL for a static media path returned by the backend."""
    if not path:
        return None
    if path.startswith("http://") or path.startswith("https://"):
        return path
    return f"{API_BASE_URL}/{path.lstrip('/')}"


__all__ = [
    "ALLOWED_VIDEO_EXTENSIONS",
    "API_BASE_URL",
    "API_PREFIX",
    "APP_DESCRIPTION",
    "APP_NAME",
    "APP_VERSION",
    "BACKEND_DIR",
    "CLIPS_MEDIA_PREFIX",
    "ENDPOINTS",
    "FRAMES_MEDIA_PREFIX",
    "MEDIA_PREFIX",
    "NODE_TYPE_COLORS",
    "NODE_TYPES",
    "PROJECT_ROOT",
    "RELATIONSHIP_BASES",
    "RELATIONSHIP_TYPES",
    "SEARCH_MODES",
    "VIDEOS_MEDIA_PREFIX",
    "Settings",
    "api_url",
    "get_settings",
    "media_url",
    "settings",
]
