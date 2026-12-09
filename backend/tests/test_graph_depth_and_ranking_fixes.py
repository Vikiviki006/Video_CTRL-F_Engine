"""Unit tests for graph depth traversal (D0-D4), budgets, and ranking fixes."""

import uuid

import pytest

from app.models.graph import RelationshipType
from app.services.graph_ranking_service import (
    RankingConfig,
    direct_similarity,
    rank_candidates,
)
from app.services.graph_service import expand_from_seeds
from tests.conftest import ScriptedSession, make_edge, make_node


def _seed_rows(nodes):
    return nodes


def test_depth_sweep_d0_through_d4_known_chain():
    """Verify exact reachable nodes at D0, D1, D2, D3, D4 on a 5-node chain."""
    n0 = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    n1 = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    n2 = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    n3 = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    n4 = make_node(node_type="FRAME", frame_id=uuid.uuid4())

    e01 = make_edge(n0, n1, RelationshipType.FOLLOWED_BY.value, weight=1.0)
    e12 = make_edge(n1, n2, RelationshipType.FOLLOWED_BY.value, weight=1.0)
    e23 = make_edge(n2, n3, RelationshipType.FOLLOWED_BY.value, weight=1.0)
    e34 = make_edge(n3, n4, RelationshipType.FOLLOWED_BY.value, weight=1.0)

    # D0: only seed n0
    s0 = ScriptedSession([_seed_rows([n0])])
    exp0 = expand_from_seeds(s0, [n0.frame_id], max_depth=0, max_nodes=50)
    assert set(exp0.nodes) == {n0.id}

    # D1: n0, n1 (never n2)
    s1 = ScriptedSession([_seed_rows([n0]), [e01], [n1]])
    exp1 = expand_from_seeds(s1, [n0.frame_id], max_depth=1, max_nodes=50)
    assert set(exp1.nodes) == {n0.id, n1.id}
    assert exp1.depth_of[n1.id] == 1

    # D2: n0, n1, n2
    s2 = ScriptedSession([_seed_rows([n0]), [e01], [n1], [e12], [n2]])
    exp2 = expand_from_seeds(s2, [n0.frame_id], max_depth=2, max_nodes=50)
    assert set(exp2.nodes) == {n0.id, n1.id, n2.id}
    assert exp2.depth_of[n2.id] == 2

    # D3: n0..n3
    s3 = ScriptedSession([_seed_rows([n0]), [e01], [n1], [e12], [n2], [e23], [n3]])
    exp3 = expand_from_seeds(s3, [n0.frame_id], max_depth=3, max_nodes=50)
    assert set(exp3.nodes) == {n0.id, n1.id, n2.id, n3.id}
    assert exp3.depth_of[n3.id] == 3

    # D4: n0..n4
    s4 = ScriptedSession(
        [_seed_rows([n0]), [e01], [n1], [e12], [n2], [e23], [n3], [e34], [n4]]
    )
    exp4 = expand_from_seeds(s4, [n0.frame_id], max_depth=4, max_nodes=50)
    assert set(exp4.nodes) == {n0.id, n1.id, n2.id, n3.id, n4.id}
    assert exp4.depth_of[n4.id] == 4


def test_cycle_prevention_and_duplicate_counting():
    """A cycle n0 -> n1 -> n0 must not revisit n0 or loop."""
    n0 = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    n1 = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    e01 = make_edge(n0, n1, RelationshipType.SIMILAR_TO.value, weight=0.9)
    e10 = make_edge(n1, n0, RelationshipType.SIMILAR_TO.value, weight=0.9)

    session = ScriptedSession([_seed_rows([n0]), [e01], [n1], [e10]])
    exp = expand_from_seeds(session, [n0.frame_id], max_depth=3, max_nodes=50)
    assert set(exp.nodes) == {n0.id, n1.id}
    assert exp.depth_of[n0.id] == 0
    assert exp.depth_of[n1.id] == 1
    assert exp.duplicate_candidates_skipped >= 1


def test_max_neighbours_per_node_prioritizes_highest_weight():
    seed = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    low = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    mid = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    high = make_node(node_type="FRAME", frame_id=uuid.uuid4())
    edges = [
        make_edge(seed, low, RelationshipType.SIMILAR_TO.value, weight=0.50),
        make_edge(seed, high, RelationshipType.SIMILAR_TO.value, weight=0.95),
        make_edge(seed, mid, RelationshipType.SIMILAR_TO.value, weight=0.80),
    ]
    session = ScriptedSession([_seed_rows([seed]), edges, [high, mid]])
    exp = expand_from_seeds(
        session,
        [seed.frame_id],
        max_depth=1,
        max_nodes=50,
        max_neighbours_per_node=2,
    )
    assert high.id in exp.nodes
    assert mid.id in exp.nodes
    assert low.id not in exp.nodes


def test_direct_similarity_ignores_temporal_edges():
    seed = make_node()
    other = make_node()
    followed = make_edge(seed, other, RelationshipType.FOLLOWED_BY.value, weight=1.0)
    pairs = {(followed.source_node_id, followed.target_node_id): followed}
    assert direct_similarity(other.id, {seed.id}, pairs) == 0.0


def test_temporal_score_is_isolated_per_video():
    v1 = uuid.uuid4()
    v2 = uuid.uuid4()
    f1 = uuid.uuid4()
    f2 = uuid.uuid4()
    cands = [
        {"frame_id": f1, "video_id": v1, "timestamp_seconds": 10.0, "vector_score": 0.5},
        {"frame_id": f2, "video_id": v2, "timestamp_seconds": 10.1, "vector_score": 0.5},
    ]
    cfg = RankingConfig(
        vector_weight=0.5, graph_weight=0.0, temporal_weight=0.5, confidence_weight=0.0
    ).validate()
    scored = rank_candidates(cands, expansion=None, config=cfg, window_seconds=5.0)
    assert all(s.temporal_score == 0.0 for s in scored)


def test_rank_candidates_promotes_expanded_frames_and_respects_cap():
    vid = uuid.uuid4()
    f_seed = uuid.uuid4()
    f_exp1 = uuid.uuid4()
    f_exp2 = uuid.uuid4()
    seed_node = make_node(node_type="FRAME", frame_id=f_seed, video_id=vid, timestamp_start=5.0)
    exp1_node = make_node(node_type="FRAME", frame_id=f_exp1, video_id=vid, timestamp_start=6.0)
    edge = make_edge(seed_node, exp1_node, RelationshipType.SIMILAR_TO.value, weight=0.92)

    s = ScriptedSession([[seed_node], [edge], [exp1_node]])
    expansion = expand_from_seeds(s, [f_seed], max_depth=1, max_nodes=10)

    seeds = [{"frame_id": f_seed, "video_id": vid, "timestamp_seconds": 5.0, "vector_score": 0.7}]
    expanded = [
        {"frame_id": f_exp1, "video_id": vid, "timestamp_seconds": 6.0, "vector_score": 0.68},
        {"frame_id": f_exp2, "video_id": vid, "timestamp_seconds": 7.0, "vector_score": 0.65},
    ]
    scored = rank_candidates(
        seeds,
        expansion,
        expanded_candidates=expanded,
        max_candidates=2,
    )
    assert len(scored) == 2
    assert {r.frame_id for r in scored} == {f_seed, f_exp1}

