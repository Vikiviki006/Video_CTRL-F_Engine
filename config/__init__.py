"""Repository-level configuration facade.

Every component that lives *outside* the FastAPI package (Streamlit, the
Supabase setup script, ad-hoc tooling) imports from here instead of reading
``os.environ`` or repeating route names and defaults.

The backend remains the owner of the settings model: this package simply adds
``backend/`` to ``sys.path`` and re-exports :class:`app.core.config.Settings`
plus the shared constants in :mod:`app.core.constants`.
"""

from config.settings import (  # noqa: F401
    ALLOWED_VIDEO_EXTENSIONS,
    API_BASE_URL,
    API_PREFIX,
    APP_NAME,
    APP_VERSION,
    BACKEND_DIR,
    CLIPS_MEDIA_PREFIX,
    ENDPOINTS,
    FRAMES_MEDIA_PREFIX,
    MEDIA_PREFIX,
    NODE_TYPE_COLORS,
    NODE_TYPES,
    PROJECT_ROOT,
    RELATIONSHIP_BASES,
    RELATIONSHIP_TYPES,
    SEARCH_MODES,
    VIDEOS_MEDIA_PREFIX,
    Settings,
    api_url,
    get_settings,
    media_url,
    settings,
)

__all__ = [
    "ALLOWED_VIDEO_EXTENSIONS",
    "API_BASE_URL",
    "API_PREFIX",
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
