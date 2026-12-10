"""Enhancement 2: Temporal-semantic graph retrieval experiments (depth sweep + reranking comparison)."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import tracemalloc
import uuid
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.schemas.graph import GraphSearchRequest
from app.services.graph_ranking_service import RankingConfig
from app.services.graph_search_service import graph_search
from app.services.model_service import get_model_service
from experiments.evaluation.metrics import evaluate_run, latency_stats

ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
KEYFRAME_CSV = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "03_Keyframe_Experiments" / "baseline_keyframes.csv"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "04_Graph_Experiments"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    get_model_service()  # warm up once

    db = SessionLocal()
    try:
        # 1. Graph configuration JSON
        graph_cfg = {
            "node_types": ["VIDEO", "SCENE", "FRAME"],
            "edge_types": ["CONTAINS", "BELONGS_TO", "FOLLOWED_BY", "PRECEDES", "SIMILAR_TO"],
            "graph_similarity_threshold": settings.GRAPH_SIMILARITY_THRESHOLD,
            "graph_similar_top_k": settings.GRAPH_SIMILAR_TOP_K,
            "graph_max_edges_per_video": settings.GRAPH_MAX_EDGES_PER_VIDEO,
            "graph_scene_window_seconds": settings.GRAPH_SCENE_WINDOW_SECONDS,
            "temporal_window_seconds": settings.TEMPORAL_WINDOW_SECONDS,
            "graph_max_depth_default": settings.GRAPH_MAX_DEPTH,
            "graph_max_nodes": settings.GRAPH_MAX_NODES,
            "graph_candidate_multiplier": settings.GRAPH_CANDIDATE_MULTIPLIER,
            "ranking_weights": {
                "alpha_vector": settings.VECTOR_WEIGHT,
                "beta_graph": settings.GRAPH_WEIGHT,
                "gamma_temporal": settings.TEMPORAL_WEIGHT,
                "delta_confidence": settings.CONFIDENCE_WEIGHT,
                "a_direct": settings.GRAPH_DIRECT_COEFF,
                "a_scene": settings.GRAPH_SCENE_COEFF,
                "a_edge_conf": settings.GRAPH_EDGE_CONF_COEFF,
                "a_temporal": settings.GRAPH_TEMPORAL_COEFF,
            },
            "enhanced_calibration": {
                "normalize_vector_scores": True,
                "depth_decay": 0.7,
            },
        }
        with open(OUT_DIR / "graph_configuration.json", "w", encoding="utf-8") as f:
            json.dump(graph_cfg, f, indent=2)

        # 2. Graph statistics per video from live DB
        build_times: Dict[str, float] = {}
        if KEYFRAME_CSV.exists():
            with open(KEYFRAME_CSV, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    build_times[row["video_filename"]] = float(row["graph_build_time_s"])

        vid_rows = db.execute(text("SELECT id, original_filename FROM videos WHERE status='ready' ORDER BY original_filename")).fetchall()
        video_id_map: Dict[str, uuid.UUID] = {r[1]: r[0] for r in vid_rows}

        stat_rows: List[Dict[str, Any]] = []
        for fname, vid in video_id_map.items():
            node_counts = dict(
                db.execute(
                    text("SELECT node_type, COUNT(*) FROM graph_nodes WHERE video_id = :vid GROUP BY node_type"),
                    {"vid": str(vid)},
                ).fetchall()
            )
            edge_counts = dict(
                db.execute(
                    text(
                        "SELECT e.relationship, COUNT(*) "
                        "FROM graph_edges e "
                        "JOIN graph_nodes n ON e.source_node_id = n.id "
                        "WHERE n.video_id = :vid GROUP BY e.relationship"
                    ),
                    {"vid": str(vid)},
                ).fetchall()
            )
            total_nodes = sum(node_counts.values())
            total_edges = sum(edge_counts.values())
            stat_rows.append({
                "video_filename": fname,
                "video_id": str(vid),
                "total_nodes": total_nodes,
                "frame_nodes": node_counts.get("FRAME", 0),
                "scene_nodes": node_counts.get("SCENE", 0),
                "video_nodes": node_counts.get("VIDEO", 0),
                "total_edges": total_edges,
                "similar_to_edges": edge_counts.get("SIMILAR_TO", 0),
                "temporal_edges": edge_counts.get("FOLLOWED_BY", 0) + edge_counts.get("PRECEDES", 0),
                "structural_edges": edge_counts.get("CONTAINS", 0) + edge_counts.get("BELONGS_TO", 0),
                "graph_build_time_s": round(build_times.get(fname, 0.0), 4),
            })
        _write_csv(OUT_DIR / "graph_statistics.csv", stat_rows)

        # Load queries
        with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
            ann_data = json.load(f)
        queries = []
        for fname, q_list in ann_data["videos"].items():
            vid = video_id_map[fname]
            for q in q_list:
                queries.append({
                    "id": q["id"],
                    "video_filename": fname,
                    "video_id": str(vid),
                    "query": q["query"],
                    "timestamps": q["timestamps"],
                    "tolerance_seconds": q.get("tolerance_seconds", 2.0),
                })

        def _eval_config(label: str, depth: int, cfg: RankingConfig) -> Dict[str, Any]:
            runs_list = []
            latencies = []
            exp_latencies = []
            expanded_nodes_list = []
            edges_traversed_list = []

            tracemalloc.start()
            for q in queries:
                req = GraphSearchRequest(
                    query=q["query"],
                    top_k=10,
                    min_score=-1.0,
                    video_id=uuid.UUID(q["video_id"]),
                    graph_depth=depth,
                    graph_enabled=(depth > 0),
                )
                t0 = time.perf_counter()
                resp = graph_search(db, req, config=cfg)
                q_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(q_ms)
                exp_latencies.append(float(resp.stage_latency_ms.get("graph_expansion", 0.0)))
                expanded_nodes_list.append(int(resp.graph_expanded_nodes))
                edges_traversed_list.append(int(resp.graph_traversed_edges))

                ranked = [
                    {
                        "frame_id": str(r.frame_id),
                        "timestamp_seconds": float(r.timestamp_seconds),
                        "score": float(r.final_score),
                    }
                    for r in resp.results
                ]
                runs_list.append({
                    "query_id": q["id"],
                    "ranked": ranked,
                    "relevant_ids": [],
                    "relevant_timestamps": q["timestamps"],
                    "tolerance_seconds": q["tolerance_seconds"],
                })
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            ir = evaluate_run(runs_list, ks=(1, 5, 10))
            lat = latency_stats(latencies)
            return {
                "experiment": label,
                "depth": depth,
                "avg_expanded_nodes": round(sum(expanded_nodes_list) / len(expanded_nodes_list), 2),
                "avg_edges_traversed": round(sum(edges_traversed_list) / len(edges_traversed_list), 2),
                "recall@1": round(ir["recall@1"], 4),
                "recall@5": round(ir["recall@5"], 4),
                "recall@10": round(ir["recall@10"], 4),
                "mrr": round(ir["mrr"], 4),
                "map": round(ir["map"], 4),
                "ndcg@10": round(ir["ndcg@10"], 4),
                "avg_latency_ms": round(lat["avg_ms"], 2),
                "p95_latency_ms": round(lat["p95_ms"], 2),
                "avg_expansion_ms": round(sum(exp_latencies) / len(exp_latencies), 2),
                "peak_traced_memory_kb": round(peak_bytes / 1024.0, 2),
            }

        # 3. Depth sweep (D0, D1, D2, D3) with calibrated reranking
        calibrated_cfg = RankingConfig(
            name="calibrated_graph",
            vector_weight=settings.VECTOR_WEIGHT,
            graph_weight=settings.GRAPH_WEIGHT,
            temporal_weight=settings.TEMPORAL_WEIGHT,
            confidence_weight=settings.CONFIDENCE_WEIGHT,
            normalize_vector_scores=True,
            depth_decay=0.7,
        ).validate()

        depth_rows = []
        for d in (0, 1, 2, 3):
            res = _eval_config(f"Depth_{d}", d, calibrated_cfg)
            depth_rows.append(res)
            print(f"Depth {d}: R@1={res['recall@1']}, R@5={res['recall@5']}, R@10={res['recall@10']}, MRR={res['mrr']}, nDCG@10={res['ndcg@10']}, lat={res['avg_latency_ms']}ms")
        _write_csv(OUT_DIR / "graph_depth_results.csv", depth_rows)

        # 4. Reranking comparison (Depth 2):
        #    - Vector-only (Depth 0)
        #    - Graph expansion WITHOUT reranking (Depth 2, vector_weight=1.0, graph_weight=0.0, temporal_weight=0.0, conf=0.0)
        #    - Graph expansion WITH uncalibrated baseline reranking (Depth 2)
        #    - Graph expansion WITH calibrated reranking (Depth 2, normalize_vector_scores=True, depth_decay=0.7)
        no_rerank_cfg = RankingConfig(
            name="expansion_no_rerank",
            vector_weight=1.0,
            graph_weight=0.0,
            temporal_weight=0.0,
            confidence_weight=0.0,
        ).validate()
        uncal_cfg = RankingConfig.from_settings(name="uncalibrated_rerank")

        rerank_rows = [
            _eval_config("Vector_Only_D0", 0, no_rerank_cfg),
            _eval_config("Graph_Expansion_No_Rerank_D2", 2, no_rerank_cfg),
            _eval_config("Graph_Uncalibrated_Rerank_D2", 2, uncal_cfg),
            _eval_config("Graph_Calibrated_Rerank_D2", 2, calibrated_cfg),
        ]
        _write_csv(OUT_DIR / "graph_reranking_results.csv", rerank_rows)
        print("\nSaved graph experiment results to", OUT_DIR)
    finally:
        db.close()


if __name__ == "__main__":
    main()
