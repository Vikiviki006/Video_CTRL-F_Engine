"""Result rendering helpers for the Streamlit UI."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from config import NODE_TYPE_COLORS, RELATIONSHIP_BASES, media_url

CONTRIBUTION_COLORS = {
    "vector": "#2563eb",
    "graph": "#10b981",
    "temporal": "#f59e0b",
    "confidence": "#8b5cf6",
}


def _st_image(path: str, caption: str) -> None:
    """st.image that works on old and new Streamlit.

    ``use_container_width`` exists on images only from Streamlit 1.40+; older
    releases use the deprecated ``use_column_width`` spelling for the same
    behaviour.
    """
    try:
        st.image(path, caption=caption, use_container_width=True)
    except TypeError:
        st.image(path, caption=caption, use_column_width=True)


def _thumbnail(url: str | None, caption: str) -> None:
    absolute = media_url(url)
    if absolute:
        _st_image(absolute, caption)
    else:
        st.caption("No thumbnail")


def render_vector_results(response: Dict[str, Any]) -> None:
    results = response.get("results", [])
    st.caption(
        f"{response.get('total', len(results))} result(s) · "
        f"{response.get('latency_ms', 0):.0f} ms"
    )
    if not results:
        st.info("No frames matched this query. Try a broader query or remove the video filter.")
        return

    for rank, item in enumerate(results, start=1):
        with st.container(border=True):
            image_col, body_col = st.columns([1, 3])
            with image_col:
                _thumbnail(
                    item.get("thumbnail_url"),
                    f"{item.get('timestamp_seconds', 0):.1f}s",
                )
            with body_col:
                st.markdown(
                    f"**#{rank} · {item.get('video_name', 'video')}**  \n"
                    f"timestamp **{item.get('timestamp_seconds', 0):.2f}s**"
                )
                st.progress(
                    max(0.0, min(1.0, float(item.get("score", 0.0)))),
                    text=f"cosine score {item.get('score', 0.0):.4f}",
                )
                st.caption(f"frame `{item.get('frame_id')}`")


def render_graph_results(response: Dict[str, Any]) -> None:
    results = response.get("results", [])
    diagnostics = {
        "Graph available": response.get("graph_available"),
        "Depth used": response.get("graph_depth"),
        "Expanded nodes": response.get("graph_expanded_nodes"),
        "Traversed edges": response.get("graph_traversed_edges"),
        "Candidate pool": response.get("candidate_pool_size"),
    }
    st.caption(
        f"{response.get('total', len(results))} result(s) · "
        f"{response.get('latency_ms', 0):.0f} ms"
    )
    with st.expander("Graph diagnostics", expanded=False):
        cols = st.columns(5)
        for col, (label, value) in zip(cols, diagnostics.items()):
            col.metric(label, "—" if value is None else value)
        if not response.get("graph_available"):
            st.warning(
                "This run did not use a graph (depth 0, graph disabled, or no graph "
                "edges for the candidate frames). Results are vector-only."
            )
        stage = response.get("stage_latency_ms", {})
        if stage:
            st.dataframe(
                pd.DataFrame(
                    [{"stage": k, "ms": round(float(v), 2)} for k, v in stage.items()]
                ),
                hide_index=True,
                use_container_width=True,
            )

    if not results:
        st.info("No frames matched this query.")
        return

    for rank, item in enumerate(results, start=1):
        with st.container(border=True):
            image_col, body_col = st.columns([1, 3])
            with image_col:
                _thumbnail(
                    item.get("thumbnail_url"),
                    f"{item.get('timestamp_seconds', 0):.1f}s",
                )
            with body_col:
                st.markdown(
                    f"**#{rank} · {item.get('video_name', 'video')}**  \n"
                    f"timestamp **{item.get('timestamp_seconds', 0):.2f}s** · "
                    f"depth reached `{item.get('graph_depth_reached')}` · "
                    f"{'seed' if item.get('is_seed') else 'expanded'}"
                )
                st.progress(
                    max(0.0, min(1.0, float(item.get("final_score", 0.0)))),
                    text=f"final score {item.get('final_score', 0.0):.4f}",
                )

                scores = {
                    "vector": item.get("vector_score", 0.0),
                    "graph": item.get("graph_score", 0.0),
                    "temporal": item.get("temporal_score", 0.0),
                    "confidence": item.get("confidence_score", 0.0),
                }
                score_cols = st.columns(4)
                for col, (name, value) in zip(score_cols, scores.items()):
                    col.metric(name, f"{float(value):.3f}")

                contributions = item.get("contributions") or {}
                if contributions:
                    st.caption("Additive contributions to the final score")
                    contribution_df = pd.DataFrame(
                        [
                            {
                                "term": k,
                                "contribution": round(float(v), 4),
                            }
                            for k, v in contributions.items()
                        ]
                    )
                    st.bar_chart(
                        contribution_df,
                        x="term",
                        y="contribution",
                        height=150,
                        color="#10b981",
                    )

                relationships = item.get("relationships") or []
                related_nodes = item.get("related_nodes") or []
                with st.expander(
                    f"Why this result? ({len(related_nodes)} related nodes, "
                    f"{len(relationships)} edges)",
                    expanded=False,
                ):
                    if relationships:
                        rows = []
                        for edge in relationships:
                            basis = edge.get("basis") or "unknown"
                            rows.append(
                                {
                                    "relationship": edge.get("relationship"),
                                    "weight": round(float(edge.get("weight", 0.0)), 4),
                                    "confidence": round(float(edge.get("confidence", 0.0)), 3),
                                    "basis": basis,
                                    "what it means": RELATIONSHIP_BASES.get(
                                        basis, basis
                                    ),
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(rows),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.caption(
                            "No edges were traversed for this frame. At depth 0 every "
                            "result is a vector seed and has no graph evidence."
                        )

                    if related_nodes:
                        st.caption("Related nodes reached by bounded traversal")
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "type": n.get("node_type"),
                                        "label": n.get("label"),
                                        "timestamp": n.get("timestamp_seconds"),
                                        "depth": n.get("depth"),
                                        "confidence": n.get("confidence"),
                                    }
                                    for n in related_nodes
                                ]
                            ),
                            hide_index=True,
                            use_container_width=True,
                        )


def render_graph_summary(graph: Dict[str, Any]) -> None:
    status = graph.get("status")
    if status == "pending":
        st.info("Indexing is still running; the graph is not ready yet.")
    elif status == "error":
        st.error("Indexing failed for this video, so no graph exists.")
    elif graph.get("node_count", 0) == 0:
        st.warning(
            "This video is marked ready but its graph is empty. That is a real "
            "state, not an error: it means no nodes were written."
        )

    cols = st.columns(4)
    cols[0].metric("Nodes", graph.get("node_count", 0))
    cols[1].metric("Edges", graph.get("edge_count", 0))
    cols[2].metric("Node types", len(graph.get("node_type_counts", {})))
    cols[3].metric("Relationships", len(graph.get("relationship_counts", {})))

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Nodes by type")
        st.dataframe(
            pd.DataFrame(
                [
                    {"type": k, "count": v}
                    for k, v in sorted(graph.get("node_type_counts", {}).items())
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    with c2:
        st.caption("Edges by relationship")
        st.dataframe(
            pd.DataFrame(
                [
                    {"relationship": k, "count": v}
                    for k, v in sorted(graph.get("relationship_counts", {}).items())
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
