"""Enhancement 5: 5-stage ablation study (A -> B -> C -> D -> E) + per-query metrics for statistical tests."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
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
from app.services.embedding_service import extract_keyframes_with_method
from app.services.graph_ranking_service import RankingConfig
from app.services.graph_search_service import graph_search
from app.services.model_service import get_model_service
from experiments.evaluation.metrics import (
    average_precision,
    evaluate_run,
    latency_stats,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from experiments.evaluation.temporal_metrics import (
    DEFAULT_CLIP_HALF_WIDTH,
    evaluate_temporal_run,
    timestamps_to_intervals,
)
from experiments.research_eval.run_temporal_localization import group_ranked_frames_to_intervals

VIDEOS_DIR = REPO_ROOT / "experiments" / "datasets" / "videos"
ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
CACHE_PATH = REPO_ROOT / "experiments" / "research_eval" / "cache_siglip2_frames.npz"
SAMPLING_CSV = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "03_Keyframe_Experiments" / "sampling_comparison.csv"
KEYFRAME_CSV = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "03_Keyframe_Experiments" / "baseline_keyframes.csv"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "06_Ablation_Study"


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
    model = get_model_service()

    # Cache text encodings after measuring real encoding latency once per query
    text_cache: Dict[str, np.ndarray] = {}
    text_lat_ms: Dict[str, float] = {}
    orig_encode_text = model.encode_text

    def cached_encode_text(texts):
        key = texts if isinstance(texts, str) else tuple(texts)
        if key in text_cache:
            return text_cache[key]
        t0 = time.perf_counter()
        res = orig_encode_text(texts)
        text_lat_ms[key] = (time.perf_counter() - t0) * 1000.0
        text_cache[key] = res
        return res

    model.encode_text = cached_encode_text

    # Read indexing times from completed keyframe experiments
    sampling_index_s = 0.0
    if SAMPLING_CSV.exists():
        with open(SAMPLING_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["method_id"] == "interval_1.0s":
                    sampling_index_s = float(r["extraction_time_s"]) + float(r["embedding_time_s"])

    adaptive_no_graph_s = 0.0
    adaptive_with_graph_s = 0.0
    if KEYFRAME_CSV.exists():
        with open(KEYFRAME_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                adaptive_no_graph_s += float(r["extraction_time_s"]) + float(r["embedding_and_flush_time_s"]) + float(r["db_commit_time_s"])
                adaptive_with_graph_s += float(r["total_indexing_time_s"])

    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
        ann_data = json.load(f)

    db = SessionLocal()
    try:
        vid_rows = db.execute(text("SELECT id, original_filename FROM videos WHERE status='ready'")).fetchall()
        video_id_map: Dict[str, uuid.UUID] = {r[1]: r[0] for r in vid_rows}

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
                    "gt_intervals": timestamps_to_intervals(q["timestamps"]),
                })

        summary_rows: List[Dict[str, Any]] = []
        per_query_rows: List[Dict[str, Any]] = []

        # --- Stage A: Vector only (fixed-rate 1.0s sampling from cached SigLIP-2 embeddings) ---
        npz = np.load(CACHE_PATH, allow_pickle=False)
        if "keys" in npz.files and "embeddings" in npz.files:
            keys_arr = npz["keys"]
            embs_arr = npz["embeddings"]
            cache_map = {str(k): embs_arr[i] for i, k in enumerate(keys_arr)}
            sep = ":"
        else:
            cache_map = {str(k): npz[k] for k in npz.files}
            sep = "::"

        video_files = sorted(VIDEOS_DIR.glob("*.mp4"))
        interval_frames: Dict[str, List[Dict[str, Any]]] = {}
        for vf in video_files:
            extracted = extract_keyframes_with_method(str(vf), method="fixed_interval", sample_interval=1.0)
            flist = []
            for fnum, ts, _ in extracted:
                k = f"{vf.name}{sep}{fnum}"
                if k not in cache_map:
                    k = f"{vf.name}:{fnum}"
                flist.append({
                    "frame_id": k,
                    "video_id": str(video_id_map[vf.name]),
                    "timestamp_seconds": float(ts),
                    "emb": cache_map[k],
                })
            interval_frames[vf.name] = flist

        runs_a: List[Dict[str, Any]] = []
        lat_a: List[float] = []
        for q in queries:
            t0 = time.perf_counter()
            q_vec = cached_encode_text(q["query"])[0]
            flist = interval_frames[q["video_filename"]]
            mat = np.vstack([f["emb"] for f in flist])
            scores = mat @ q_vec
            order = np.argsort(-scores)[:10]
            ranked = [
                {
                    "frame_id": flist[int(pos)]["frame_id"],
                    "video_id": flist[int(pos)]["video_id"],
                    "timestamp_seconds": flist[int(pos)]["timestamp_seconds"],
                    "score": float(scores[pos]),
                }
                for pos in order
            ]
            q_ms = (time.perf_counter() - t0) * 1000.0
            lat_a.append(q_ms)
            runs_a.append({
                "query_id": q["id"],
                "video_filename": q["video_filename"],
                "ranked": ranked,
                "relevant_ids": [],
                "relevant_timestamps": q["timestamps"],
                "tolerance_seconds": q["tolerance_seconds"],
                "gt_intervals": q["gt_intervals"],
            })

        def _record_stage(stage_id: str, desc: str, runs_list: List[Dict[str, Any]], latencies: List[float], half_w: float, idx_time_s: float) -> None:
            ir = evaluate_run(runs_list, ks=(1, 5, 10))
            tr = evaluate_temporal_run(runs_list, default_half_width=half_w)
            lat = latency_stats(latencies)
            row = {
                "stage": stage_id,
                "configuration": desc,
                "num_queries": len(runs_list),
                "recall@1": round(ir["recall@1"], 4),
                "recall@5": round(ir["recall@5"], 4),
                "recall@10": round(ir["recall@10"], 4),
                "mrr": round(ir["mrr"], 4),
                "map": round(ir["map"], 4),
                "ndcg@10": round(ir["ndcg@10"], 4),
                "mean_tiou": round(tr["mean_temporal_iou"], 4),
                "recall@iou_0.5": round(tr["temporal_recall@5_iou_0.5"], 4),
                "avg_query_latency_ms": round(lat["avg_ms"], 2),
                "p95_query_latency_ms": round(lat["p95_ms"], 2),
                "indexing_time_s": round(idx_time_s, 2),
            }
            summary_rows.append(row)
            print(
                f"{stage_id}: R@1={row['recall@1']:.4f}, R@5={row['recall@5']:.4f}, "
                f"R@10={row['recall@10']:.4f}, MRR={row['mrr']:.4f}, nDCG@10={row['ndcg@10']:.4f}, "
                f"tIoU={row['mean_tiou']:.4f}, lat={row['avg_query_latency_ms']}ms"
            )
            for run in runs_list:
                ranked = run["ranked"]
                ts = run["relevant_timestamps"]
                tol = float(run["tolerance_seconds"])
                tr_q = evaluate_temporal_run([run], default_half_width=half_w)
                per_query_rows.append({
                    "stage": stage_id,
                    "query_id": run["query_id"],
                    "video_filename": run["video_filename"],
                    "recall@1": round(recall_at_k(ranked, 1, [], ts, tol), 4),
                    "recall@5": round(recall_at_k(ranked, 5, [], ts, tol), 4),
                    "recall@10": round(recall_at_k(ranked, 10, [], ts, tol), 4),
                    "mrr": round(reciprocal_rank(ranked, [], ts, tol), 4),
                    "map": round(average_precision(ranked, [], ts, tol), 4),
                    "ndcg@10": round(ndcg_at_k(ranked, 10, [], ts, tol), 4),
                    "mean_tiou": round(tr_q["mean_temporal_iou"], 4),
                })
            _write_csv(OUT_DIR / "ablation_results.csv", summary_rows)
            _write_csv(OUT_DIR / "ablation_per_query.csv", per_query_rows)

        _record_stage("A", "Vector only (fixed-rate 1.0s sampling)", runs_a, lat_a, DEFAULT_CLIP_HALF_WIDTH, sampling_index_s)

        # --- Stages B, C, D, E on live PostgreSQL DB ---
        no_rerank_cfg = RankingConfig(
            name="vector_only",
            vector_weight=1.0,
            graph_weight=0.0,
            temporal_weight=0.0,
            confidence_weight=0.0,
        ).validate()
        calibrated_cfg = RankingConfig(
            name="calibrated_graph",
            vector_weight=settings.VECTOR_WEIGHT,
            graph_weight=settings.GRAPH_WEIGHT,
            temporal_weight=settings.TEMPORAL_WEIGHT,
            confidence_weight=settings.CONFIDENCE_WEIGHT,
            normalize_vector_scores=True,
            depth_decay=0.7,
        ).validate()

        db_stages = [
            ("B", "Vector + adaptive extraction", 0, no_rerank_cfg, False, DEFAULT_CLIP_HALF_WIDTH, adaptive_no_graph_s),
            ("C", "Vector + adaptive extraction + temporal grouping", 0, no_rerank_cfg, True, 1.0, adaptive_no_graph_s),
            ("D", "Vector + adaptive extraction + temporal grouping + graph expansion", 2, no_rerank_cfg, True, 1.0, adaptive_with_graph_s),
            ("E", "Complete framework (calibrated graph reranking)", 2, calibrated_cfg, True, 1.0, adaptive_with_graph_s),
        ]

        for stage_id, desc, depth, cfg, use_grouping, half_w, idx_s in db_stages:
            runs_list = []
            latencies = []
            for q in queries:
                was_cached = q["query"] in text_cache
                req = GraphSearchRequest(
                    query=q["query"],
                    top_k=20 if use_grouping else 10,
                    min_score=-1.0,
                    video_id=uuid.UUID(q["video_id"]),
                    graph_depth=depth,
                    graph_enabled=(depth > 0),
                )
                t0 = time.perf_counter()
                resp = graph_search(db, req, config=cfg)
                raw_ranked = [
                    {
                        "frame_id": str(r.frame_id),
                        "video_id": str(r.video_id),
                        "timestamp_seconds": float(r.timestamp_seconds),
                        "score": float(r.final_score),
                    }
                    for r in resp.results
                ]
                if use_grouping:
                    ranked = group_ranked_frames_to_intervals(
                        raw_ranked,
                        window_seconds=settings.TEMPORAL_GROUP_WINDOW,
                        half_width_seconds=half_w,
                        top_k=10,
                    )
                else:
                    ranked = raw_ranked[:10]
                q_ms = (time.perf_counter() - t0) * 1000.0
                if was_cached:
                    q_ms += text_lat_ms[q["query"]]
                latencies.append(q_ms)

                runs_list.append({
                    "query_id": q["id"],
                    "video_filename": q["video_filename"],
                    "ranked": ranked,
                    "relevant_ids": [],
                    "relevant_timestamps": q["timestamps"],
                    "tolerance_seconds": q["tolerance_seconds"],
                    "gt_intervals": q["gt_intervals"],
                })
            _record_stage(stage_id, desc, runs_list, latencies, half_w, idx_s)

        _write_csv(OUT_DIR / "ablation_results.csv", summary_rows)
        _write_csv(OUT_DIR / "ablation_per_query.csv", per_query_rows)
        print(f"Saved ablation outputs to {OUT_DIR}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
