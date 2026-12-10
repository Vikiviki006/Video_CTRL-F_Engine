"""Enhancement 4: Temporal grouping & localization evaluation (tIoU, Recall@IoU 0.3/0.5/0.7)."""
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
from experiments.evaluation.temporal_metrics import (
    DEFAULT_CLIP_HALF_WIDTH,
    TemporalInterval,
    best_temporal_iou,
    evaluate_temporal_run,
    prediction_to_interval,
    timestamps_to_intervals,
)

ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "07_Temporal_Localization"


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def group_ranked_frames_to_intervals(
    ranked_frames: List[Dict[str, Any]],
    *,
    window_seconds: float = 3.0,
    half_width_seconds: float = 1.0,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Group retrieved frames per video into contiguous temporal intervals [segment_start, segment_end]."""
    if not ranked_frames:
        return []

    by_video: Dict[str, List[Dict[str, Any]]] = {}
    for r in ranked_frames:
        by_video.setdefault(str(r["video_id"]), []).append(r)

    grouped_out: List[Dict[str, Any]] = []
    for vid, items in by_video.items():
        by_time = sorted(items, key=lambda x: x["timestamp_seconds"])
        clusters: List[List[Dict[str, Any]]] = [[by_time[0]]]
        for item in by_time[1:]:
            if item["timestamp_seconds"] - clusters[-1][-1]["timestamp_seconds"] <= window_seconds:
                clusters[-1].append(item)
            else:
                clusters.append([item])

        for cluster in clusters:
            best = max(cluster, key=lambda x: x["score"])
            seg_start = max(0.0, cluster[0]["timestamp_seconds"] - half_width_seconds)
            seg_end = cluster[-1]["timestamp_seconds"] + half_width_seconds
            grouped_out.append({
                "frame_id": best["frame_id"],
                "video_id": vid,
                "timestamp_seconds": best["timestamp_seconds"],
                "segment_start": round(seg_start, 3),
                "segment_end": round(seg_end, 3),
                "cluster_size": len(cluster),
                "score": best["score"],
            })

    grouped_out.sort(key=lambda x: x["score"], reverse=True)
    return grouped_out[:top_k]


def _fmt_intervals(intervals: List[TemporalInterval]) -> str:
    return "; ".join(f"[{iv.start:.2f}, {iv.end:.2f}]" for iv in intervals)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    model = get_model_service()

    # Cache text encodings after measuring real encoding latency once per query
    text_cache: Dict[str, Any] = {}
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

    db = SessionLocal()
    try:
        vid_rows = db.execute(text("SELECT id, original_filename FROM videos WHERE status='ready'")).fetchall()
        video_id_map: Dict[str, uuid.UUID] = {r[1]: r[0] for r in vid_rows}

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
                    "gt_intervals": timestamps_to_intervals(q["timestamps"]),
                })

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

        experiments = [
            ("Vector_Only_Ungrouped", 0, no_rerank_cfg, False, DEFAULT_CLIP_HALF_WIDTH),
            ("Vector_Only_Grouped", 0, no_rerank_cfg, True, 1.0),
            ("Graph_D2_Calibrated_Ungrouped", 2, calibrated_cfg, False, DEFAULT_CLIP_HALF_WIDTH),
            ("Graph_D2_Calibrated_Grouped", 2, calibrated_cfg, True, 1.0),
        ]

        summary_rows: List[Dict[str, Any]] = []
        pred_rows: List[Dict[str, Any]] = []

        for label, depth, cfg, use_grouping, half_w in experiments:
            runs_list: List[Dict[str, Any]] = []
            latencies: List[float] = []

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

                pred_ivs = [
                    iv for iv in (
                        prediction_to_interval(item, default_half_width=half_w)
                        for item in ranked[:5]
                    )
                    if iv is not None
                ]
                top1_iv = pred_ivs[0] if pred_ivs else None
                top1_tiou = best_temporal_iou(top1_iv, q["gt_intervals"]) if top1_iv else 0.0
                pred_rows.append({
                    "method": label,
                    "query_id": q["id"],
                    "video_filename": q["video_filename"],
                    "gt_intervals": _fmt_intervals(q["gt_intervals"]),
                    "top1_pred_interval": f"[{top1_iv.start:.2f}, {top1_iv.end:.2f}]" if top1_iv else "N/A",
                    "top1_tiou": round(top1_tiou, 4),
                    "num_pred_intervals": len(ranked),
                    "top5_pred_intervals": _fmt_intervals(pred_ivs),
                })

            ir_res = evaluate_run(runs_list, ks=(1, 5, 10))
            t_res = evaluate_temporal_run(runs_list, default_half_width=half_w)
            lat = latency_stats(latencies)
            row = {
                "method": label,
                "graph_depth": depth,
                "temporal_grouping": use_grouping,
                "num_queries": len(queries),
                "mean_tiou": round(t_res["mean_temporal_iou"], 4),
                "recall@1_iou_0.3": round(t_res["temporal_recall@1_iou_0.3"], 4),
                "recall@1_iou_0.5": round(t_res["temporal_recall@1_iou_0.5"], 4),
                "recall@1_iou_0.7": round(t_res["temporal_recall@1_iou_0.7"], 4),
                "recall@5_iou_0.3": round(t_res["temporal_recall@5_iou_0.3"], 4),
                "recall@5_iou_0.5": round(t_res["temporal_recall@5_iou_0.5"], 4),
                "recall@5_iou_0.7": round(t_res["temporal_recall@5_iou_0.7"], 4),
                "recall@1": round(ir_res["recall@1"], 4),
                "recall@5": round(ir_res["recall@5"], 4),
                "recall@10": round(ir_res["recall@10"], 4),
                "mrr": round(ir_res["mrr"], 4),
                "ndcg@10": round(ir_res["ndcg@10"], 4),
                "avg_latency_ms": round(lat["avg_ms"], 2),
            }
            summary_rows.append(row)
            print(
                f"{label}: Mean_tIoU={row['mean_tiou']:.4f}, "
                f"R@5_IoU0.3={row['recall@5_iou_0.3']:.4f}, "
                f"R@5_IoU0.5={row['recall@5_iou_0.5']:.4f}, "
                f"R@5_IoU0.7={row['recall@5_iou_0.7']:.4f}"
            )

        _write_csv(OUT_DIR / "temporal_iou_results.csv", summary_rows)
        _write_csv(OUT_DIR / "predicted_intervals.csv", pred_rows)
        print(f"Saved temporal localization outputs to {OUT_DIR}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
