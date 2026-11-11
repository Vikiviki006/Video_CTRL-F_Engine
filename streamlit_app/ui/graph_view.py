"""Plotly rendering of a video's relational graph."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence

import plotly.graph_objects as go

from config import NODE_TYPE_COLORS, RELATIONSHIP_BASES

RELATIONSHIP_COLORS = {
    "CONTAINS": "#94a3b8",
    "BELONGS_TO": "#cbd5e1",
    "FOLLOWED_BY": "#3b82f6",
    "PRECEDES": "#60a5fa",
    "SIMILAR_TO": "#ef4444",
    "DEPICTS": "#a855f7",
    "OCCURS_NEAR": "#f59e0b",
}

NODE_Y = {"VIDEO": 2.4, "SCENE": 1.3, "FRAME": 0.0, "OBJECT": 0.7, "TEXT": 0.7, "CONCEPT": 0.7}
NODE_SIZE = {"VIDEO": 26, "SCENE": 18, "FRAME": 9, "OBJECT": 14, "TEXT": 14, "CONCEPT": 14}


def _node_hover(node: Dict[str, Any]) -> str:
    parts = [
        f"<b>{node.get('node_type')}</b>",
        f"key: {node.get('entity_key')}",
    ]
    if node.get("label"):
        parts.append(f"label: {node['label']}")
    if node.get("timestamp_start") is not None:
        parts.append(f"t: {node['timestamp_start']:.2f}s")
    parts.append(f"confidence: {node.get('confidence', 0):.2f}")
    return "<br>".join(parts)


def build_figure(
    graph: Dict[str, Any],
    *,
    node_types: Sequence[str] | None = None,
    relationships: Sequence[str] | None = None,
    max_nodes: int = 600,
) -> go.Figure:
    """Build a timeline-style graph figure.

    Frames sit on the time axis, scenes one row above and the video root at the
    top. That layout makes the two things this graph actually models visible at
    a glance: *where* a node is in the timeline and *what contains it*.
    """
    nodes: List[Dict[str, Any]] = list(graph.get("nodes", []))[:max_nodes]
    node_ids = {n["id"] for n in nodes}
    edges = [
        e
        for e in graph.get("edges", [])
        if e.get("source_node_id") in node_ids and e.get("target_node_id") in node_ids
    ]

    if node_types:
        keep = set(node_types)
        nodes = [n for n in nodes if n.get("node_type") in keep]
        node_ids = {n["id"] for n in nodes}
    if relationships:
        keep_r = set(relationships)
        edges = [
            e
            for e in edges
            if e.get("relationship") in keep_r
            and e.get("source_node_id") in node_ids
            and e.get("target_node_id") in node_ids
        ]

    if not nodes:
        fig = go.Figure()
        fig.add_annotation(
            text="No graph nodes match the current filters.",
            showarrow=False,
            font=dict(size=15),
        )
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10))
        return fig

    coords: Dict[str, tuple[float, float]] = {}
    type_counts: Dict[str, int] = {}
    for node in nodes:
        ntype = node.get("node_type", "CONCEPT")
        idx = type_counts.get(ntype, 0)
        type_counts[ntype] = idx + 1
        t = node.get("timestamp_start")
        if t is None:
            t = node.get("timestamp_seconds")
        x = float(t) if t is not None else -1.0 - idx * 0.35
        if ntype == "VIDEO":
            x = min(
                (float(n.get("timestamp_start") or 0) for n in nodes),
                default=0.0,
            ) - 4.0
        coords[node["id"]] = (x, NODE_Y.get(ntype, 0.5) + (idx % 3) * 0.06)

    fig = go.Figure()

    # Edges, grouped by relationship so the legend is readable.
    by_relationship: Dict[str, List[Dict[str, Any]]] = {}
    for edge in edges:
        by_relationship.setdefault(edge.get("relationship", "RELATED_TO"), []).append(edge)

    for relationship, group in sorted(by_relationship.items()):
        xs: List[float | None] = []
        ys: List[float | None] = []
        for edge in group:
            x0, y0 = coords[edge["source_node_id"]]
            x1, y1 = coords[edge["target_node_id"]]
            xs.extend([x0, x1, None])
            ys.extend([y0, y1, None])
        width = 2.4 if relationship == "SIMILAR_TO" else 1.1
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=RELATIONSHIP_COLORS.get(relationship, "#cbd5e1"), width=width),
                hoverinfo="skip",
                name=relationship,
                legendgroup="edges",
            )
        )

    # Nodes, grouped by type.
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for node in nodes:
        by_type.setdefault(node.get("node_type", "CONCEPT"), []).append(node)

    for ntype, group in sorted(by_type.items()):
        fig.add_trace(
            go.Scatter(
                x=[coords[n["id"]][0] for n in group],
                y=[coords[n["id"]][1] for n in group],
                mode="markers+text" if ntype in {"VIDEO", "SCENE"} else "markers",
                marker=dict(
                    size=[NODE_SIZE.get(ntype, 10) for _ in group],
                    color=NODE_TYPE_COLORS.get(ntype, "#64748b"),
                    line=dict(width=1, color="#ffffff"),
                ),
                text=[n.get("label") or "" for n in group] if ntype in {"VIDEO", "SCENE"} else None,
                textposition="top center",
                textfont=dict(size=10),
                hovertext=[_node_hover(n) for n in group],
                hoverinfo="text",
                name=ntype,
                legendgroup="nodes",
            )
        )

    fig.update_layout(
        height=480,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="time (seconds)", zeroline=False),
        yaxis=dict(
            showticklabels=False,
            zeroline=False,
            range=[-0.5, 3.0],
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="closest",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def relationship_legend() -> Dict[str, str]:
    """Plain-English explanation of every edge basis, for the UI expander."""
    return dict(RELATIONSHIP_BASES)
