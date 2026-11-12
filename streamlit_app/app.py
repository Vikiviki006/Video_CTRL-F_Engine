"""VideoCtrl-F — Streamlit UI.

Run from the repository root:

    streamlit run streamlit_app/app.py

The UI is a client of the FastAPI backend. Start the backend first (see
HOW_TO_RUN.md); this app never imports torch, SQLAlchemy or the model.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# ``streamlit run streamlit_app/app.py`` puts streamlit_app/ on sys.path, not
# the repository root. Make the shared config package importable either way.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from config import (
    ALLOWED_VIDEO_EXTENSIONS,
    API_BASE_URL,
    APP_NAME,
    APP_VERSION,
    NODE_TYPE_COLORS,
    NODE_TYPES,
    RELATIONSHIP_BASES,
    RELATIONSHIP_TYPES,
    SEARCH_MODES,
    settings,
)
from streamlit_app.api_client import ApiClient, BackendError, ready_videos
from streamlit_app.ui.graph_view import build_figure
from streamlit_app.ui.results import (
    render_graph_results,
    render_graph_summary,
    render_vector_results,
)

st.set_page_config(
    page_title=settings.STREAMLIT_PAGE_TITLE,
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

client = ApiClient()


@st.cache_data(ttl=5, show_spinner=False)
def load_videos() -> list[dict]:
    return client.list_videos().get("videos", [])


@st.cache_data(ttl=30, show_spinner=False)
def load_graph(video_id: str) -> dict:
    return client.get_video_graph(video_id)


def backend_status() -> tuple[bool, str]:
    try:
        payload = client.health()
        return payload.get("status") == "ok", "connected"
    except BackendError as exc:
        return False, str(exc)


def database_status() -> tuple[bool, str]:
    """Backend -> database connectivity report (never contains credentials)."""
    try:
        payload = client.health_db()
    except BackendError as exc:
        return False, str(exc)
    if payload.get("status") != "ok":
        return False, str(payload.get("detail", "database error"))
    report = payload.get("database", {})
    return True, (
        f"{report.get('provider')} · {report.get('host')} · "
        f"{report.get('mode')} · SSL {'on' if report.get('ssl') else 'off'}"
    )


STATUS_EMOJI = {
    "queued": "🕒 Queued",
    "processing": "⚙️ Processing",
    "ready": "✅ Ready",
    "failed": "❌ Failed",
}


def status_text(status: str | None) -> str:
    return STATUS_EMOJI.get(status or "", status or "??")


def video_label(video: dict) -> str:
    duration = video.get("duration_seconds")
    duration_text = f"{duration:.0f}s" if duration else "?"
    return (
        f"{status_text(video.get('status'))} · "
        f"{video.get('original_filename', 'video')} · {duration_text} · "
        f"{video.get('id', '')[:8]}"
    )


def upload_and_poll(file) -> None:
    """Upload a file, then poll the backend until indexing reaches a terminal state.

    The lifecycle is shown live: uploading -> queued -> processing -> ready/failed.
    """
    size_mb = file.size / 1_048_576 if file.size else 0.0
    try:
        with st.status(
            f"Uploading {file.name} ({size_mb:.1f} MB)…", expanded=True
        ) as status_box:
            st.write("Sending file to the backend…")
            created = client.upload_video(
                file.name,
                file.getvalue(),
                file.type or "video/mp4",
            )
            video_id = created.get("id")
            st.write(
                f"Upload complete — `{created.get('original_filename')}` queued "
                f"for indexing (id `{video_id[:8]}`…)."
            )

            deadline = time.time() + 1_800  # 30 min hard cap
            while True:
                payload = client.get_video(video_id)
                state = payload.get("status")
                if state == "processing":
                    st.write(
                        "Extracting adaptive keyframes, embedding with "
                        "SigLIP-2 and building the relational graph…"
                    )
                elif state == "failed":
                    break
                elif state == "ready":
                    break
                if time.time() > deadline:
                    state = "timeout"
                    break
                time.sleep(3)

        if state == "ready":
            st.toast(f"{created.get('original_filename')} is ready to search 🎉")
        elif state == "failed":
            st.error(
                "Indexing failed: "
                + (payload.get("error_message") or "unknown error")
            )
        else:
            st.warning(
                "Indexing is still running after 30 minutes. The video keeps "
                "processing in the background — check the library table."
            )
        st.cache_data.clear()
        st.rerun()
    except BackendError as exc:
        st.error(str(exc))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🎬 VideoCtrl-F")
    st.caption("Adaptive keyframes · SigLIP-2 · relational graph re-ranking")

    ok, message = backend_status()
    if ok:
        st.success(f"Backend connected\n\n{API_BASE_URL}")
        db_ok, db_message = database_status()
        if db_ok:
            st.caption(f"Database: {db_message}")
        else:
            st.warning(f"Database unavailable\n\n{db_message}")
    else:
        st.error(f"Backend unavailable\n\n{message}")

    page = st.radio(
        "Navigate",
        ["Search", "Upload & library", "Graph explorer", "About"],
        label_visibility="collapsed",
    )

    st.divider()
    st.caption(f"v{APP_VERSION}")
    if st.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# ---------------------------------------------------------------------------
# Load videos once per rerun
# ---------------------------------------------------------------------------

try:
    videos = load_videos()
    videos_error = None
except BackendError as exc:
    videos = []
    videos_error = str(exc)

searchable = ready_videos(videos)

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

if page == "Search":
    st.header("Semantic search")
    st.caption(
        "Search keyframes by meaning. Graph-aware mode re-ranks the vector "
        "candidates using scenes, time and measured frame similarity."
    )

    if videos_error:
        st.error(videos_error)
        st.stop()

    with st.form("search_form"):
        query = st.text_input(
            "Query",
            placeholder="e.g. speaker drawing a diagram on a whiteboard",
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            mode = st.radio("Mode", SEARCH_MODES, horizontal=False)
        with c2:
            top_k = st.slider("Top K", 1, 50, 10)
        with c3:
            depth = st.slider(
                "Graph depth (0 = vector baseline)",
                0,
                max(0, settings.GRAPH_MAX_DEPTH),
                min(2, max(0, settings.GRAPH_MAX_DEPTH)),
                help=(
                    "Hard-capped by GRAPH_MAX_DEPTH in .env. Depth 0 is a true "
                    "vector-only ranking, identical to the baseline API."
                ),
            )

        video_options = [None] + [v["id"] for v in searchable]
        selected_video = st.selectbox(
            "Video filter",
            video_options,
            format_func=lambda vid: "All ready videos"
            if vid is None
            else video_label(next(v for v in searchable if v["id"] == vid)),
        )
        submitted = st.form_submit_button("Search", type="primary")

    if submitted:
        if not query.strip():
            st.warning("Enter a query first.")
        else:
            try:
                with st.spinner("Embedding query and searching…"):
                    if mode == SEARCH_MODES[0]:
                        response = client.graph_search(
                            query, selected_video, top_k, depth
                        )
                        st.session_state["graph_response"] = response
                        st.session_state.pop("vector_response", None)
                    else:
                        response = client.search(query, selected_video, top_k)
                        st.session_state["vector_response"] = response
                        st.session_state.pop("graph_response", None)
            except BackendError as exc:
                st.error(str(exc))

    if "vector_response" in st.session_state:
        st.subheader("Vector-only results (baseline)")
        render_vector_results(st.session_state["vector_response"])

    if "graph_response" in st.session_state:
        response = st.session_state["graph_response"]
        st.subheader("Graph-aware results")
        render_graph_results(response)

# ---------------------------------------------------------------------------
# Upload & library
# ---------------------------------------------------------------------------

elif page == "Upload & library":
    st.header("Upload & library")
    st.caption(
        "The page follows the whole pipeline live: upload → queued → "
        "processing (keyframes, SigLIP-2 embeddings, graph) → ready. You can "
        "leave the page; indexing continues in the backend."
    )

    if videos_error:
        st.error(videos_error)

    uploaded = st.file_uploader(
        "Choose a video",
        type=[ext.lstrip(".") for ext in sorted(ALLOWED_VIDEO_EXTENSIONS)],
    )
    if uploaded is not None:
        st.caption(f"{uploaded.name} · {uploaded.size / 1_048_576:.1f} MB")
        if st.button("Upload and index", type="primary"):
            upload_and_poll(uploaded)

    st.divider()
    st.subheader("Videos")
    if not videos:
        st.info("No videos yet. Upload one above.")
    else:
        table = pd.DataFrame(
            [
                {
                    "status": status_text(v.get("status")),
                    "file": v.get("original_filename"),
                    "duration_s": round(v.get("duration_seconds") or 0, 1),
                    "decoded_frames": v.get("frame_count"),
                    "id": v.get("id"),
                    "error": v.get("error_message"),
                }
                for v in videos
            ]
        )
        st.dataframe(table, hide_index=True, use_container_width=True)

        pending = [v for v in videos if v.get("status") in {"queued", "processing"}]
        if pending:
            auto = st.toggle(
                "Auto-refresh while indexing",
                value=st.session_state.get("auto_refresh", True),
            )
            st.session_state["auto_refresh"] = auto
            if auto:
                st.caption(
                    "Polling every 4 s — statuses update automatically until "
                    "every video is ready or failed."
                )
                time.sleep(4)
                st.rerun()
        failed = [v for v in videos if v.get("status") == "failed"]
        if failed:
            st.warning("Some videos failed. Inspect the error column.")

# ---------------------------------------------------------------------------
# Graph explorer
# ---------------------------------------------------------------------------

elif page == "Graph explorer":
    st.header("Relational graph explorer")
    st.caption(
        "Every edge in this graph has a recorded basis: deterministic "
        "containment, real timestamp ordering, or measured cosine similarity."
    )

    if videos_error:
        st.error(videos_error)
        st.stop()
    if not videos:
        st.info("Upload and index a video first.")
        st.stop()

    selected = st.selectbox(
        "Video",
        [v["id"] for v in videos],
        format_func=lambda vid: video_label(next(v for v in videos if v["id"] == vid)),
    )

    try:
        graph = load_graph(selected)
    except BackendError as exc:
        st.error(str(exc))
        st.stop()

    render_graph_summary(graph)

    if graph.get("nodes"):
        st.divider()
        f1, f2 = st.columns(2)
        with f1:
            chosen_types = st.multiselect(
                "Node types",
                options=[t for t in NODE_TYPES if t in graph.get("node_type_counts", {})],
                default=[t for t in NODE_TYPES if t in graph.get("node_type_counts", {})],
            )
        with f2:
            chosen_relationships = st.multiselect(
                "Relationships",
                options=[
                    r
                    for r in RELATIONSHIP_TYPES
                    if r in graph.get("relationship_counts", {})
                ],
                default=[
                    r
                    for r in RELATIONSHIP_TYPES
                    if r in graph.get("relationship_counts", {})
                ],
            )

        st.plotly_chart(
            build_figure(
                graph,
                node_types=chosen_types,
                relationships=chosen_relationships,
            ),
            use_container_width=True,
        )

        with st.expander("What the relationships mean"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"basis": k, "meaning": v}
                        for k, v in RELATIONSHIP_BASES.items()
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "There is no concept layer in the shipped configuration: no object "
                "detector, OCR engine, ASR model or captioner is registered, so "
                "DEPICTS edges are never invented."
            )

        with st.expander("Raw nodes and edges"):
            st.caption("Nodes")
            st.dataframe(pd.DataFrame(graph.get("nodes", [])), hide_index=True)
            st.caption("Edges")
            st.dataframe(pd.DataFrame(graph.get("edges", [])), hide_index=True)

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------

else:
    st.header("About VideoCtrl-F")
    st.markdown(
        f"""
**{APP_NAME}** is an adaptive keyframe and SigLIP-2 based semantic video
retrieval framework, extended with a relational knowledge-graph layer and
graph-aware re-ranking.

**Pipeline**

1. Decode the video and retain keyframes with a structural-difference rule.
2. Embed each keyframe with SigLIP-2 (1152-d, L2-normalised).
3. Index the embeddings in PostgreSQL + pgvector (HNSW, cosine).
4. Build a per-video relational graph: `VIDEO → SCENE → FRAME`, temporal
   ordering edges, and `SIMILAR_TO` edges whose weights are measured cosine
   similarities.
5. Search: embed the text query, fetch vector candidates, expand the graph
   under hard depth/node caps, then re-rank with the four-term score
   (`vector`, `graph`, `temporal`, `confidence`).
"""
    )
    st.subheader("Configuration in use")
    try:
        database_mode = settings.database_provider
        database_host = settings.database_target.host
    except RuntimeError:
        database_mode = "not configured"
        database_host = "—"
    st.dataframe(
        pd.DataFrame(
            [
                {"setting": "API base URL", "value": API_BASE_URL},
                {"setting": "Model", "value": settings.MODEL_NAME},
                {"setting": "Database", "value": database_mode},
                {"setting": "Database host", "value": database_host},
                {"setting": "Graph enabled", "value": str(settings.GRAPH_ENABLED)},
                {"setting": "Max depth", "value": str(settings.GRAPH_MAX_DEPTH)},
                {"setting": "Max nodes", "value": str(settings.GRAPH_MAX_NODES)},
                {"setting": "Similarity threshold", "value": str(settings.GRAPH_SIMILARITY_THRESHOLD)},
                {"setting": "Weights (v/g/t/c)", "value": f"{settings.VECTOR_WEIGHT}/{settings.GRAPH_WEIGHT}/{settings.TEMPORAL_WEIGHT}/{settings.CONFIDENCE_WEIGHT}"},
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.subheader("Documentation")
    st.markdown(
        "- `docs/RELATIONAL_GRAPH.md` — how the graph is built, traversed and scored\n"
        "- `HOW_TO_RUN.md` — complete setup and run instructions\n"
        "- `docs/EVALUATION.md` — evaluation metrics"
    )
    st.caption(
        "The UI never fabricates graph evidence. If a run used no graph, it says so."
    )
