"""Single source of truth for values shared across the codebase.

Anything that is *not* environment-dependent belongs here: route prefixes,
media URL prefixes, the accepted video extensions, and the graph vocabulary.
Environment-dependent values stay in :mod:`app.core.config`.

The Streamlit app and the Supabase setup scripts import this module through the
repository-level :mod:`config` package, so the UI and the backend can never
disagree about a route name or an accepted file type.
"""

from __future__ import annotations

APP_NAME = "VideoCtrl-F"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Adaptive Keyframe and SigLIP-2 Based Semantic Video Retrieval Framework "
    "with a relational graph layer and graph-aware re-ranking"
)

# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

API_PREFIX = "/api/v1"

ENDPOINTS = {
    "health": "/health",
    "health_db": "/health/db",
    "videos": f"{API_PREFIX}/videos",
    "video": f"{API_PREFIX}/videos/{{video_id}}",
    "video_graph": f"{API_PREFIX}/videos/{{video_id}}/graph",
    "search": f"{API_PREFIX}/search",
    "graph_search": f"{API_PREFIX}/search/graph",
    "clip": f"{API_PREFIX}/search/clip/{{frame_id}}",
}

# ---------------------------------------------------------------------------
# Static media
# ---------------------------------------------------------------------------

MEDIA_PREFIX = "/media"
FRAMES_MEDIA_PREFIX = f"{MEDIA_PREFIX}/frames"
CLIPS_MEDIA_PREFIX = f"{MEDIA_PREFIX}/clips"
VIDEOS_MEDIA_PREFIX = f"{MEDIA_PREFIX}/videos"

# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}

# ---------------------------------------------------------------------------
# Relational graph vocabulary (mirrors app.models.graph)
# ---------------------------------------------------------------------------

NODE_TYPES = ("VIDEO", "SCENE", "FRAME", "OBJECT", "TEXT", "CONCEPT")

RELATIONSHIP_TYPES = (
    "CONTAINS",
    "DEPICTS",
    "BELONGS_TO",
    "FOLLOWED_BY",
    "PRECEDES",
    "SIMILAR_TO",
    "RELATED_TO",
    "SUPPORTS",
    "ASSOCIATED_WITH",
    "OCCURS_NEAR",
)

RELATIONSHIP_BASES = {
    "deterministic_containment": "deterministic containment of a built node",
    "timestamp_ordering": "measured timestamp ordering of retained keyframes",
    "measured_cosine_similarity": "measured cosine similarity between frame embeddings",
}

NODE_TYPE_COLORS = {
    "VIDEO": "#2563eb",
    "SCENE": "#f59e0b",
    "FRAME": "#10b981",
    "OBJECT": "#8b5cf6",
    "TEXT": "#ec4899",
    "CONCEPT": "#64748b",
}

# ---------------------------------------------------------------------------
# UI text reused by Streamlit
# ---------------------------------------------------------------------------

SEARCH_MODES = ("Graph-aware (recommended)", "Vector only (baseline)")
VIDEO_STATUSES = ("queued", "processing", "ready", "failed")
