"""Baseline execution of the unmodified VideoCtrl-F pipeline on the 7-video corpus."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import cv2
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.models.video import Video
from app.schemas.graph import GraphSearchRequest
from app.services.embedding_service import (
    extract_adaptive_keyframes,
    process_and_store_embeddings,
)
from app.services.graph_ranking_service import ablation_configs
from app.services.graph_search_service import graph_search
from app.services.graph_service import build_graph_for_video
from app.services.model_service import get_model_service
from experiments.evaluation.metrics import evaluate_run, latency_stats
from experiments.evaluation.temporal_metrics import (
    evaluate_temporal_run,
    timestamps_to_intervals,
)

VIDEOS_DIR = REPO_ROOT / "experiments" / "datasets" / "videos"
ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
KEYFRAME_OUT = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "03_Keyframe_Experiments" / "baseline_keyframes.csv"
BASELINE_OUT = REPO_ROOT / "experiments" / "research_eval" / "results_baseline"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _index_all(db, video_files, video_id_map, keyframe_rows):
    for vf in video_files:
        cap = cv2.VideoCapture(str(vf))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total_frames / fps if fps > 0 else 0.0
        cap.release()

        vid = uuid.uuid4()
        video_id_map[vf.name] = vid
        video = Video(
            id=vid,
            filename=vf.name,
            original_filename=vf.name,
            path=str(vf),
            duration_seconds=duration,
            fps=fps,
            frame_count=total_frames,
            status="processing",
        )
        db.add(video)
        db.commit()

        t_ext0 = time.perf_counter()
        retained = extract_adaptive_keyframes(str(vf))
        t_ext = time.perf_counter() - t_ext0

        t_emb0 = time.perf_counter()
        inserted = process_and_store_embeddings(db, vid, str(vf), retained)
        t_emb = time.perf_counter() - t_emb0

        t_grp0 = time.perf_counter()
        g_res = build_graph_for_video(db, vid)
        t_grp = time.perf_counter() - t_grp0

        t_db0 = time.perf_counter()
        video.status = "ready"
        db.commit()
        t_db = time.perf_counter() - t_db0

        reduction_pct = (1.0 - (len(retained) / max(total_frames, 1))) * 100.0
        keyframe_rows.append({
            "video_filename": vf.name,
            "video_id": str(vid),
            "duration_seconds": round(duration, 3),
            "fps": round(fps, 3),
            "original_frames": total_frames,
            "selected_keyframes": len(retained),
            "reduction_percent": round(reduction_pct, 3),
            "extraction_time_s": round(t_ext, 4),
            "embedding_and_flush_time_s": round(t_emb, 4),
            "graph_build_time_s": round(t_grp, 4),
            "db_commit_time_s": round(t_db, 4),
            "total_indexing_time_s": round(t_ext + t_emb + t_grp + t_db, 4),
            "stored_vectors": inserted,
            "graph_nodes": g_res.nodes_created,
            "graph_edges": g_res.edges_created,
        })
        print(
            f"Indexed {vf.name}: {total_frames} -> {len(retained)} keyframes "
            f"({reduction_pct:.2f}% reduction), ext={t_ext:.2f}s, emb={t_emb:.2f}s, graph={t_grp:.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Skip indexing and evaluate already-indexed videos in DB.")
    args = parser.parse_args()

    BASELINE_OUT.mkdir(parents=True, exist_ok=True)
    settings = get_settings()

    # Warm up SigLIP-2 once before timing per-video embedding
    t0 = time.perf_counter()
    model = get_model_service()
    model_load_s = time.perf_counter() - t0
    print(f"SigLIP-2 loaded in {model_load_s:.2f}s on {model.device} (dim={model.embedding_dim})")

    db = SessionLocal()
    try:
        video_files = sorted(VIDEOS_DIR.glob("*.mp4"))
        video_id_map: Dict[str, uuid.UUID] = {}
        if args.eval_only:
            rows = db.execute(text("SELECT id, original_filename FROM videos WHERE status='ready'")).fetchall()
            for r in rows:
                video_id_map[r[1]] = r[0]
            print(f"Loaded {len(video_id_map)} ready videos from DB.")
        else:
            # Clean DB for reproducible baseline
            db.execute(text("TRUNCATE TABLE graph_edges, graph_nodes, video_frames, videos CASCADE"))
            db.commit()
        keyframe_rows: List[Dict[str, Any]] = []

        if not args.eval_only:
            _index_all(db, video_files, video_id_map, keyframe_rows)
            _write_csv(KEYFRAME_OUT, keyframe_rows)

        # Load annotations and evaluate baseline (A: vector only, depth=0; D: existing production graph, depth=2)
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

        configs = ablation_configs()
        summary_rows = []
        per_query_rows = []

        for cond_key, depth in [("A", 0), ("D", 2)]:
            cfg = configs[cond_key]
            runs_list: List[Dict[str, Any]] = []
            latencies: List[float] = []

            for q in queries:
                req = GraphSearchRequest(
                    query=q["query"],
                    top_k=10,
                    min_score=-1.0,
                    video_id=uuid.UUID(q["video_id"]),
                    graph_depth=depth,
                    graph_enabled=(depth > 0),
                )
                t_q0 = time.perf_counter()
                resp = graph_search(db, req, config=cfg)
                q_ms = (time.perf_counter() - t_q0) * 1000.0
                latencies.append(q_ms)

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
                    "video_filename": q["video_filename"],
                    "ranked": ranked,
                    "relevant_ids": [],
                    "relevant_timestamps": q["timestamps"],
                    "tolerance_seconds": q["tolerance_seconds"],
                    "gt_intervals": timestamps_to_intervals(q["timestamps"]),
                })

            ir_res = evaluate_run(runs_list, ks=(1, 5, 10))
            temp_res = evaluate_temporal_run(runs_list)
            lat = latency_stats(latencies)

            summary_rows.append({
                "condition": f"Baseline_{cond_key}",
                "description": cfg.name,
                "graph_depth": depth,
                "num_queries": len(queries),
                "recall@1": round(ir_res["recall@1"], 4),
                "recall@5": round(ir_res["recall@5"], 4),
                "recall@10": round(ir_res["recall@10"], 4),
                "precision@10": round(ir_res["precision@10"], 4),
                "mrr": round(ir_res["mrr"], 4),
                "map": round(ir_res["map"], 4),
                "ndcg@10": round(ir_res["ndcg@10"], 4),
                "mean_tiou": round(temp_res["mean_temporal_iou"], 4),
                "recall@iou_0.3": round(temp_res["temporal_recall@5_iou_0.3"], 4),
                "recall@iou_0.5": round(temp_res["temporal_recall@5_iou_0.5"], 4),
                "recall@iou_0.7": round(temp_res["temporal_recall@5_iou_0.7"], 4),
                "avg_query_latency_ms": round(lat["avg_ms"], 2),
                "p95_query_latency_ms": round(lat["p95_ms"], 2),
            })

            for run_item in runs_list:
                pq = evaluate_run([run_item], ks=(1, 5, 10))
                tq = evaluate_temporal_run([run_item])
                per_query_rows.append({
                    "condition": f"Baseline_{cond_key}",
                    "query_id": run_item["query_id"],
                    "video_filename": run_item["video_filename"],
                    "recall@1": round(pq["recall@1"], 4),
                    "recall@5": round(pq["recall@5"], 4),
                    "recall@10": round(pq["recall@10"], 4),
                    "mrr": round(pq["mrr"], 4),
                    "map": round(pq["map"], 4),
                    "ndcg@10": round(pq["ndcg@10"], 4),
                    "best_tiou_top1": round(tq["mean_temporal_iou"], 4),
                })

        _write_csv(BASELINE_OUT / "baseline_summary.csv", summary_rows)
        _write_csv(BASELINE_OUT / "baseline_per_query.csv", per_query_rows)
        with open(BASELINE_OUT / "video_id_map.json", "w", encoding="utf-8") as f:
            json.dump({k: str(v) for k, v in video_id_map.items()}, f, indent=2)

        print("\n=== BASELINE SUMMARY ===")
        for r in summary_rows:
            print(r)
    finally:
        db.close()


if __name__ == "__main__":
    main()
