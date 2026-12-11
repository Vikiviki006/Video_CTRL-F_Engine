"""Charades-STA benchmark evaluation for VideoCtrl-F (SigLIP-2 + Relational Graph + Temporal Grouping)."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import get_settings
from app.services.embedding_service import extract_adaptive_keyframes
from app.services.model_service import get_model_service
from experiments.evaluation.metrics import (
    average_precision,
    evaluate_run,
    latency_stats,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from experiments.evaluation.temporal_metrics import (
    TemporalInterval,
    best_temporal_iou,
    evaluate_temporal_run,
    prediction_to_interval,
)
from experiments.research_eval.run_temporal_localization import group_ranked_frames_to_intervals

CHARADES_DIR = REPO_ROOT / "experiments" / "datasets" / "charades_sta"
CHARADES_VIDEOS_DIR = CHARADES_DIR / "videos"
CHARADES_CSV = CHARADES_DIR / "charades-sta-test-small.csv"
CACHE_PATH = CHARADES_DIR / "cache_siglip2_charades.npz"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "12_Charades_STA_Evaluation"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("charades_sta_eval")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_cache(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as npz:
        return {str(k): npz[k].astype(np.float32) for k in npz.files}


def _save_cache(path: Path, cache_map: Dict[str, np.ndarray]) -> None:
    if not cache_map:
        return
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **cache_map)
    tmp.replace(path)


def _build_video_graph(
    video_id: str,
    frames: List[Dict[str, Any]],
    *,
    scene_window_s: float = 3.0,
    temporal_window_s: float = 5.0,
    sim_threshold: float = 0.80,
    sim_top_k: int = 5,
) -> Dict[str, Any]:
    """Build relational graph (VIDEO, SCENE, FRAME + structural/temporal/SIMILAR_TO edges) for one video."""
    n = len(frames)
    # Assign scene IDs by 3.0s gap
    scene_ids: List[int] = []
    cur_scene = 0
    for i, fr in enumerate(frames):
        if i > 0 and (fr["timestamp_seconds"] - frames[i - 1]["timestamp_seconds"]) > scene_window_s:
            cur_scene += 1
        scene_ids.append(cur_scene)
    num_scenes = cur_scene + 1 if n > 0 else 0

    structural_edges = n + num_scenes  # VIDEO->SCENE + SCENE->FRAME (or bidirectional /2)
    temporal_edges = 0
    adj: Dict[int, List[Tuple[int, str, float]]] = {i: [] for i in range(n)}

    for i in range(n):
        for j in range(i + 1, n):
            dt = frames[j]["timestamp_seconds"] - frames[i]["timestamp_seconds"]
            if dt <= temporal_window_s:
                w = max(0.1, 1.0 - dt / max(temporal_window_s, 1e-6))
                adj[i].append((j, "FOLLOWED_BY", w))
                adj[j].append((i, "PRECEDES", w))
                temporal_edges += 2

    similar_edges = 0
    if n > 1:
        embs = np.vstack([f["emb"] for f in frames])
        sim_mat = embs @ embs.T
        np.fill_diagonal(sim_mat, -1.0)
        for i in range(n):
            order = np.argsort(-sim_mat[i])[:sim_top_k]
            for j in order:
                s = float(sim_mat[i, j])
                if s >= sim_threshold:
                    adj[i].append((int(j), "SIMILAR_TO", s))
                    similar_edges += 1

    return {
        "video_id": video_id,
        "total_nodes": 1 + num_scenes + n,
        "frame_nodes": n,
        "scene_nodes": num_scenes,
        "video_nodes": 1,
        "total_edges": structural_edges + temporal_edges + similar_edges,
        "similar_to_edges": similar_edges,
        "temporal_edges": temporal_edges,
        "structural_edges": structural_edges,
        "scene_ids": scene_ids,
        "adj": adj,
    }


def _rank_with_graph(
    frames: List[Dict[str, Any]],
    graph: Dict[str, Any],
    q_vec: np.ndarray,
    *,
    depth: int,
    calibrate: bool,
    alpha: float = 0.65,
    beta: float = 0.20,
    gamma: float = 0.10,
    delta: float = 0.05,
    depth_decay: float = 0.7,
    top_k: int = 20,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Run vector retrieval + bounded BFS expansion + (un)calibrated reranking."""
    n = len(frames)
    if n == 0:
        return [], 0, 0
    embs = np.vstack([f["emb"] for f in frames])
    raw_sims = np.clip(embs @ q_vec, 0.0, 1.0)

    seed_order = np.argsort(-raw_sims)[: min(n, max(top_k, 10))]
    seed_set = set(int(i) for i in seed_order)

    if depth == 0:
        ranked = [
            {
                "frame_id": frames[int(i)]["frame_id"],
                "video_id": graph["video_id"],
                "timestamp_seconds": frames[int(i)]["timestamp_seconds"],
                "score": float(raw_sims[int(i)]),
            }
            for i in seed_order[:top_k]
        ]
        return ranked, 0, 0

    # Bounded BFS up to `depth`
    visited_depth: Dict[int, int] = {i: 0 for i in seed_set}
    frontier = list(seed_set)
    edges_traversed = 0
    adj = graph["adj"]
    for d in range(1, depth + 1):
        next_frontier: List[int] = []
        for u in frontier:
            for v, _, _ in adj[u]:
                edges_traversed += 1
                if v not in visited_depth:
                    visited_depth[v] = d
                    next_frontier.append(v)
        frontier = next_frontier
        if not frontier:
            break

    candidates = list(visited_depth.keys())
    seed_scenes = {graph["scene_ids"][s] for s in seed_set}

    if calibrate:
        cand_vecs = np.array([float(raw_sims[c]) for c in candidates], dtype=np.float64)
        vmin, vmax = float(cand_vecs.min()), float(cand_vecs.max())
        norm_map = {
            c: (float(raw_sims[c]) - vmin) / (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0
            for c in candidates
        }
    else:
        norm_map = {c: float(raw_sims[c]) for c in candidates}

    scored: List[Dict[str, Any]] = []
    for c in candidates:
        hop = visited_depth[c]
        v_score = norm_map[c]

        # Graph sub-signals
        sim_weights = [w for nb, et, w in adj[c] if et == "SIMILAR_TO" and nb in seed_set]
        direct_sim = max(sim_weights) if sim_weights else 0.0
        scene_overlap = 1.0 if graph["scene_ids"][c] in seed_scenes else 0.0
        all_weights = [w for nb, _, w in adj[c] if nb in visited_depth]
        edge_conf = float(np.mean(all_weights)) if all_weights else 0.0
        temp_weights = [w for nb, et, w in adj[c] if et in ("FOLLOWED_BY", "PRECEDES") and nb in seed_set]
        temp_adj = max(temp_weights) if temp_weights else 0.0

        g_score = 0.40 * direct_sim + 0.25 * scene_overlap + 0.20 * edge_conf + 0.15 * temp_adj
        if calibrate:
            g_score *= depth_decay ** hop
        t_score = temp_adj
        c_score = 1.0 if c in seed_set else (depth_decay ** hop)
        final_score = alpha * v_score + beta * g_score + gamma * t_score + delta * c_score

        scored.append({
            "frame_id": frames[c]["frame_id"],
            "video_id": graph["video_id"],
            "timestamp_seconds": frames[c]["timestamp_seconds"],
            "score": float(final_score),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k], len(candidates), edges_traversed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VideoCtrl-F on Charades-STA test subset.")
    parser.add_argument("--limit-videos", type=int, default=15, help="Number of Charades-STA videos to evaluate")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = get_settings()

    mp4_map = {p.stem: p for p in CHARADES_VIDEOS_DIR.rglob("*.mp4")}
    with open(CHARADES_CSV, "r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    # Group queries by video and pick first N videos deterministically
    by_vid: Dict[str, List[Dict[str, Any]]] = {}
    for idx, r in enumerate(raw_rows):
        vid = r["video"]
        if vid not in mp4_map:
            continue
        by_vid.setdefault(vid, []).append({
            "query_id": f"charades_{idx:03d}_{vid}",
            "video": vid,
            "start": float(r["start"]),
            "end": float(r["end"]),
            "query": r["query"].strip(),
        })

    selected_vids = sorted(by_vid.keys())[: args.limit_videos]
    queries = [q for v in selected_vids for q in by_vid[v]]
    logger.info("Selected %d Charades-STA videos and %d queries.", len(selected_vids), len(queries))

    # Extract adaptive keyframes
    frames_by_video: Dict[str, List[Dict[str, Any]]] = {}
    manifest_rows: List[Dict[str, Any]] = []
    flat_keys: List[str] = []
    flat_imgs: List[Image.Image] = []

    for vid in selected_vids:
        vp = mp4_map[vid]
        extracted = extract_adaptive_keyframes(str(vp))
        flist = []
        for fnum, ts, bgr in extracted:
            k = f"{vid}::{fnum}"
            rgb = bgr[:, :, ::-1]
            flist.append({
                "frame_id": k,
                "video_id": vid,
                "timestamp_seconds": float(ts),
            })
            flat_keys.append(k)
            flat_imgs.append(Image.fromarray(rgb))
        frames_by_video[vid] = flist
        manifest_rows.append({
            "video_id": vid,
            "filename": vp.name,
            "num_keyframes": len(flist),
            "num_queries": len(by_vid[vid]),
        })
    _write_csv(OUT_DIR / "charades_sta_manifest.csv", manifest_rows)
    logger.info("Extracted %d adaptive keyframes across %d Charades-STA videos.", len(flat_keys), len(selected_vids))

    # Encode with SigLIP-2 + incremental cache
    model = get_model_service()
    cache_map = _load_cache(CACHE_PATH)
    missing = [i for i, k in enumerate(flat_keys) if k not in cache_map]
    logger.info("SigLIP-2 cache: %d/%d hits (%d to encode)", len(flat_keys) - len(missing), len(flat_keys), len(missing))

    t_enc0 = time.perf_counter()
    for pos in range(0, len(missing), args.batch_size):
        chunk = missing[pos : pos + args.batch_size]
        imgs = [flat_imgs[i] for i in chunk]
        embs = model.encode_images(imgs)
        for j, orig_idx in enumerate(chunk):
            cache_map[flat_keys[orig_idx]] = embs[j].astype(np.float32)
        _save_cache(CACHE_PATH, cache_map)
        logger.info("  Encoded %d/%d new frames (%.1fs)", min(pos + len(chunk), len(missing)), len(missing), time.perf_counter() - t_enc0)

    for vid, flist in frames_by_video.items():
        for fr in flist:
            fr["emb"] = cache_map[fr["frame_id"]]

    # Build relational graphs
    graphs: Dict[str, Dict[str, Any]] = {}
    graph_stats_rows: List[Dict[str, Any]] = []
    for vid in selected_vids:
        t_g0 = time.perf_counter()
        g = _build_video_graph(vid, frames_by_video[vid])
        g_ms = (time.perf_counter() - t_g0) * 1000.0
        graphs[vid] = g
        graph_stats_rows.append({
            "video_id": vid,
            "total_nodes": g["total_nodes"],
            "frame_nodes": g["frame_nodes"],
            "scene_nodes": g["scene_nodes"],
            "video_nodes": g["video_nodes"],
            "total_edges": g["total_edges"],
            "similar_to_edges": g["similar_to_edges"],
            "temporal_edges": g["temporal_edges"],
            "structural_edges": g["structural_edges"],
            "graph_build_ms": round(g_ms, 2),
        })
    _write_csv(OUT_DIR / "charades_sta_graph_statistics.csv", graph_stats_rows)

    # Encode all queries once (measuring latency)
    q_vecs: Dict[str, np.ndarray] = {}
    q_txt_ms: Dict[str, float] = {}
    for q in queries:
        t0 = time.perf_counter()
        q_vecs[q["query_id"]] = model.encode_text(q["query"])[0].astype(np.float32)
        q_txt_ms[q["query_id"]] = (time.perf_counter() - t0) * 1000.0

    # Evaluate 4 configurations
    configs = [
        ("SigLIP2_Vector_Only_D0", 0, False, False),
        ("SigLIP2_Graph_D2_Uncalibrated", 2, False, False),
        ("SigLIP2_Graph_D2_Calibrated", 2, True, False),
        ("SigLIP2_Graph_D2_Calibrated_Grouped", 2, True, True),
    ]

    summary_rows: List[Dict[str, Any]] = []
    per_query_rows: List[Dict[str, Any]] = []

    for method_name, depth, calibrate, use_grouping in configs:
        runs: List[Dict[str, Any]] = []
        latencies: List[float] = []
        for q in queries:
            vid = q["video"]
            gt_iv = TemporalInterval(start=q["start"], end=q["end"])
            # Relevant timestamps = any frame inside [start, end] (or midpoint with half-width tolerance)
            flist = frames_by_video[vid]
            rel_ts = [f["timestamp_seconds"] for f in flist if q["start"] <= f["timestamp_seconds"] <= q["end"]]
            if not rel_ts:
                rel_ts = [(q["start"] + q["end"]) / 2.0]
            tol = max(2.0, (q["end"] - q["start"]) / 2.0)

            t0 = time.perf_counter()
            raw_ranked, exp_nodes, exp_edges = _rank_with_graph(
                flist,
                graphs[vid],
                q_vecs[q["query_id"]],
                depth=depth,
                calibrate=calibrate,
                top_k=20 if use_grouping else 10,
            )
            if use_grouping:
                ranked = group_ranked_frames_to_intervals(
                    raw_ranked,
                    window_seconds=settings.TEMPORAL_GROUP_WINDOW,
                    half_width_seconds=1.0,
                    top_k=10,
                )
            else:
                ranked = raw_ranked[:10]
            q_ms = q_txt_ms[q["query_id"]] + (time.perf_counter() - t0) * 1000.0
            latencies.append(q_ms)

            runs.append({
                "query_id": q["query_id"],
                "video": vid,
                "ranked": ranked,
                "relevant_timestamps": rel_ts,
                "tolerance_seconds": tol,
                "gt_intervals": [gt_iv],
            })

            top1_tiou = (
                best_temporal_iou(
                    prediction_to_interval(ranked[0], default_half_width=1.0 if use_grouping else 2.5),
                    [gt_iv],
                )
                if ranked
                else 0.0
            )
            per_query_rows.append({
                "method": method_name,
                "query_id": q["query_id"],
                "video": vid,
                "gt_interval": f"[{q['start']:.2f}, {q['end']:.2f}]",
                "recall@1": round(recall_at_k(ranked, 1, [], rel_ts, tol), 4),
                "recall@5": round(recall_at_k(ranked, 5, [], rel_ts, tol), 4),
                "recall@10": round(recall_at_k(ranked, 10, [], rel_ts, tol), 4),
                "mrr": round(reciprocal_rank(ranked, [], rel_ts, tol), 4),
                "ndcg@10": round(ndcg_at_k(ranked, 10, [], rel_ts, tol), 4),
                "top1_tiou": round(top1_tiou, 4),
            })

        ir = evaluate_run(runs, ks=(1, 5, 10))
        tr = evaluate_temporal_run(runs, default_half_width=1.0 if use_grouping else 2.5)
        lat = latency_stats(latencies)
        summary_rows.append({
            "method": method_name,
            "num_videos": len(selected_vids),
            "num_queries": len(queries),
            "num_keyframes": len(flat_keys),
            "recall@1": round(ir["recall@1"], 4),
            "recall@5": round(ir["recall@5"], 4),
            "recall@10": round(ir["recall@10"], 4),
            "mrr": round(ir["mrr"], 4),
            "map": round(ir["map"], 4),
            "ndcg@10": round(ir["ndcg@10"], 4),
            "mean_tiou": round(tr["mean_temporal_iou"], 4),
            "r@5_iou_0.3": round(tr["temporal_recall@5_iou_0.3"], 4),
            "r@5_iou_0.5": round(tr["temporal_recall@5_iou_0.5"], 4),
            "r@5_iou_0.7": round(tr["temporal_recall@5_iou_0.7"], 4),
            "avg_latency_ms": round(lat["avg_ms"], 2),
        })
        logger.info(
            "%s: R@1=%.4f R@5=%.4f R@10=%.4f MRR=%.4f nDCG@10=%.4f tIoU=%.4f R@5_IoU0.5=%.4f",
            method_name,
            ir["recall@1"],
            ir["recall@5"],
            ir["recall@10"],
            ir["mrr"],
            ir["ndcg@10"],
            tr["mean_temporal_iou"],
            tr["temporal_recall@5_iou_0.5"],
        )

    _write_csv(OUT_DIR / "charades_sta_results.csv", summary_rows)
    _write_csv(OUT_DIR / "charades_sta_per_query.csv", per_query_rows)
    logger.info("Saved Charades-STA evaluation outputs to %s", OUT_DIR)


if __name__ == "__main__":
    main()
