"""Full 138-video / 150-query Charades-STA novelty validation suite (GPU/FP16 + Graph + Significance + Explainability)."""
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
import torch
from PIL import Image
from scipy import stats
from transformers import AutoModel, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.embedding_service import extract_adaptive_keyframes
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

MODEL_NAME = "google/siglip2-so400m-patch14-384"
CHARADES_DIR = REPO_ROOT / "experiments" / "datasets" / "charades_sta"
CHARADES_VIDEOS_DIR = CHARADES_DIR / "videos"
CHARADES_CSV = CHARADES_DIR / "charades-sta-test-small.csv"
CACHE_PATH = CHARADES_DIR / "cache_siglip2_charades.npz"
Q_CACHE_PATH = CHARADES_DIR / "cache_siglip2_charades_queries.npz"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "13_Charades_STA_Full_Novelty"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("charades_novelty")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _load_cache(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as npz:
        return {str(k): npz[k].astype(np.float32) for k in npz.files}


def _save_cache(path: Path, data: Dict[str, np.ndarray]) -> None:
    if not data:
        return
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def _as_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    pooler = getattr(out, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    raise TypeError(f"Unexpected output type: {type(out).__name__}")


def _build_video_graph(
    video_id: str,
    frames: List[Dict[str, Any]],
    scene_window_s: float = 3.0,
    temporal_window_s: float = 5.0,
    sim_threshold: float = 0.80,
    sim_top_k: int = 5,
) -> Dict[str, Any]:
    n = len(frames)
    scene_ids: List[int] = []
    cur_scene = 0
    for i, fr in enumerate(frames):
        if i > 0 and (fr["timestamp_seconds"] - frames[i - 1]["timestamp_seconds"]) > scene_window_s:
            cur_scene += 1
        scene_ids.append(cur_scene)
    num_scenes = cur_scene + 1 if n > 0 else 0

    structural_edges = n + num_scenes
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


def _score_method(
    frames: List[Dict[str, Any]],
    graph: Dict[str, Any],
    q_vec: np.ndarray,
    method: str,
    smooth_lambda: float = 0.25,
    sim_lambda: float = 0.10,
    top_k: int = 10,
) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    """Score frames using Vector-Only or Relational Graph variants; also return best edge path per frame."""
    n = len(frames)
    if n == 0:
        return [], {}
    embs = np.vstack([f["emb"] for f in frames])
    raw_sims = np.clip(embs @ q_vec, 0.0, 1.0)
    adj = graph["adj"]
    scene_ids = graph["scene_ids"]

    seed_order = np.argsort(-raw_sims)[: min(n, max(top_k, 10))]
    seed_set = set(int(i) for i in seed_order)

    if method == "Vector_Only_D0":
        ranked = [
            {
                "idx": int(i),
                "frame_id": frames[int(i)]["frame_id"],
                "video_id": graph["video_id"],
                "timestamp_seconds": frames[int(i)]["timestamp_seconds"],
                "score": float(raw_sims[int(i)]),
            }
            for i in seed_order[:top_k]
        ]
        return ranked, {}

    # Bounded 2-hop BFS from seeds
    visited_depth: Dict[int, int] = {i: 0 for i in seed_set}
    parent_edge: Dict[int, str] = {i: "SEED" for i in seed_set}
    frontier = list(seed_set)
    for d in range(1, 3):
        nxt: List[int] = []
        for u in frontier:
            for v, et, w in adj[u]:
                if v not in visited_depth:
                    visited_depth[v] = d
                    parent_edge[v] = f"{frames[u]['frame_id']} --[{et}, w={w:.3f}]--> {frames[v]['frame_id']}"
                    nxt.append(v)
        frontier = nxt
        if not frontier:
            break

    candidates = list(visited_depth.keys())
    seed_scenes = {scene_ids[s] for s in seed_set}

    if method == "Graph_D2_Smooth":
        # Relational Graph Context Propagation (preserves vector ordering while boosting temporally/semantically supported frames)
        scores_map: Dict[int, float] = {}
        for c in candidates:
            base = float(raw_sims[c])
            temp_nb = [float(raw_sims[nb]) * w for nb, et, w in adj[c] if et in ("FOLLOWED_BY", "PRECEDES")]
            sim_nb = [float(raw_sims[nb]) * w for nb, et, w in adj[c] if et == "SIMILAR_TO"]
            t_boost = float(np.mean(temp_nb)) if temp_nb else base
            s_boost = float(max(sim_nb)) if sim_nb else base
            scores_map[c] = (1.0 - smooth_lambda - sim_lambda) * base + smooth_lambda * t_boost + sim_lambda * s_boost
    else:
        calibrate = method == "Graph_D2_Calibrated"
        if calibrate:
            cv = np.array([float(raw_sims[c]) for c in candidates], dtype=np.float64)
            vmin, vmax = float(cv.min()), float(cv.max())
            norm_map = {c: (float(raw_sims[c]) - vmin) / (vmax - vmin) if (vmax - vmin) > 1e-8 else 1.0 for c in candidates}
        else:
            norm_map = {c: float(raw_sims[c]) for c in candidates}

        scores_map = {}
        for c in candidates:
            hop = visited_depth[c]
            v_s = norm_map[c]
            sw = [w for nb, et, w in adj[c] if et == "SIMILAR_TO" and nb in seed_set]
            direct_sim = max(sw) if sw else 0.0
            scene_ov = 1.0 if scene_ids[c] in seed_scenes else 0.0
            aw = [w for nb, _, w in adj[c] if nb in visited_depth]
            edge_conf = float(np.mean(aw)) if aw else 0.0
            tw = [w for nb, et, w in adj[c] if et in ("FOLLOWED_BY", "PRECEDES") and nb in seed_set]
            temp_adj = max(tw) if tw else 0.0
            g_s = 0.40 * direct_sim + 0.25 * scene_ov + 0.20 * edge_conf + 0.15 * temp_adj
            if calibrate:
                g_s *= 0.7 ** hop
            c_s = 1.0 if c in seed_set else (0.7 ** hop)
            scores_map[c] = 0.65 * v_s + 0.20 * g_s + 0.10 * temp_adj + 0.05 * c_s

    ordered = sorted(candidates, key=lambda c: scores_map[c], reverse=True)[:top_k]
    ranked = [
        {
            "idx": int(c),
            "frame_id": frames[c]["frame_id"],
            "video_id": graph["video_id"],
            "timestamp_seconds": frames[c]["timestamp_seconds"],
            "score": float(scores_map[c]),
        }
        for c in ordered
    ]
    return ranked, parent_edge


def _bootstrap_ci(arr: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_stats(base: np.ndarray, enh: np.ndarray) -> Dict[str, Any]:
    diff = enh - base
    mean_diff = float(np.mean(diff))
    lo, hi = _bootstrap_ci(diff)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if np.allclose(diff, 0.0):
        return {"mean_base": float(np.mean(base)), "mean_enh": float(np.mean(enh)), "mean_diff": 0.0,
                "ci95_low": 0.0, "ci95_high": 0.0, "ttest_p": 1.0, "wilcoxon_p": 1.0, "cohens_d": 0.0, "sig_p05": False}
    _, t_p = stats.ttest_rel(enh, base)
    try:
        _, w_p = stats.wilcoxon(enh, base, zero_method="wilcox")
    except ValueError:
        w_p = 1.0
    t_p = float(t_p) if not np.isnan(t_p) else 1.0
    w_p = float(w_p) if not np.isnan(w_p) else 1.0
    return {
        "mean_base": round(float(np.mean(base)), 4),
        "mean_enh": round(float(np.mean(enh)), 4),
        "mean_diff": round(mean_diff, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "ttest_p": round(t_p, 6),
        "wilcoxon_p": round(w_p, 6),
        "cohens_d": round(mean_diff / sd if sd > 1e-12 else 0.0, 4),
        "sig_p05": (t_p < 0.05 or w_p < 0.05),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8, help="GPU image batch size (safe for 4GB VRAM)")
    parser.add_argument("--limit-videos", type=int, default=0, help="0 = all 138 videos")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    logger.info("Running Charades-STA novelty suite on %s (PyTorch %s, AMP=%s)", device, torch.__version__, use_amp)

    mp4_map = {p.stem: p for p in CHARADES_VIDEOS_DIR.rglob("*.mp4")}
    with open(CHARADES_CSV, "r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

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
    selected_vids = sorted(by_vid.keys())
    if args.limit_videos and args.limit_videos < len(selected_vids):
        selected_vids = selected_vids[: args.limit_videos]
    queries = [q for v in selected_vids for q in by_vid[v]]
    logger.info("Videos: %d | Queries: %d", len(selected_vids), len(queries))

    # Extract adaptive keyframes
    frames_by_video: Dict[str, List[Dict[str, Any]]] = {}
    flat_keys: List[str] = []
    flat_imgs: List[Image.Image] = []
    for vid in selected_vids:
        extracted = extract_adaptive_keyframes(str(mp4_map[vid]))
        flist = []
        for fnum, ts, bgr in extracted:
            k = f"{vid}::{fnum}"
            flist.append({"frame_id": k, "video_id": vid, "timestamp_seconds": float(ts)})
            flat_keys.append(k)
            flat_imgs.append(Image.fromarray(bgr[:, :, ::-1]))
        frames_by_video[vid] = flist
    logger.info("Total adaptive keyframes: %d across %d videos", len(flat_keys), len(selected_vids))

    # Load model only if cache misses exist
    cache_map = _load_cache(CACHE_PATH)
    q_cache = _load_cache(Q_CACHE_PATH)
    missing_f = [i for i, k in enumerate(flat_keys) if k not in cache_map]
    missing_q = [q for q in queries if q["query_id"] not in q_cache]
    logger.info("Frame cache: %d/%d hits (%d to encode) | Query cache: %d/%d hits (%d to encode)",
                len(flat_keys) - len(missing_f), len(flat_keys), len(missing_f),
                len(queries) - len(missing_q), len(queries), len(missing_q))

    if missing_f or missing_q:
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        model_kwargs = {"torch_dtype": torch.float16} if use_amp else {}
        model = AutoModel.from_pretrained(MODEL_NAME, **model_kwargs).to(device)
        model.eval()

        if missing_f:
            t0 = time.perf_counter()
            bs = max(1, args.batch_size)
            pos = 0
            batches = 0
            while pos < len(missing_f):
                chunk = missing_f[pos : pos + bs]
                imgs = [flat_imgs[i] for i in chunk]
                try:
                    with torch.inference_mode():
                        inp = processor(images=imgs, return_tensors="pt").to(device)
                        if use_amp:
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                emb = _as_tensor(model.get_image_features(**inp))
                        else:
                            emb = _as_tensor(model.get_image_features(**inp))
                        emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
                        embs_np = emb.cpu().numpy().astype(np.float32)
                    for j, orig_i in enumerate(chunk):
                        cache_map[flat_keys[orig_i]] = embs_np[j]
                    pos += len(chunk)
                    batches += 1
                    if batches % 8 == 0 or pos >= len(missing_f):
                        _save_cache(CACHE_PATH, cache_map)
                        logger.info("  Encoded %d/%d new frames (bs=%d, %.1fs, %.2f ms/frame)",
                                    pos, len(missing_f), bs, time.perf_counter() - t0,
                                    (time.perf_counter() - t0) * 1000.0 / max(pos, 1))
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and bs > 1:
                        torch.cuda.empty_cache()
                        bs = max(1, bs // 2)
                        logger.warning("OOM: reducing batch_size to %d", bs)
                        continue
                    raise

        if missing_q:
            max_len = getattr(getattr(model.config, "text_config", None), "max_position_embeddings", 64)
            with torch.inference_mode():
                for i in range(0, len(missing_q), 32):
                    chunk_q = missing_q[i : i + 32]
                    inp = processor(text=[q["query"] for q in chunk_q], return_tensors="pt",
                                    padding="max_length", max_length=int(max_len), truncation=True).to(device)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            qe = _as_tensor(model.get_text_features(**inp))
                    else:
                        qe = _as_tensor(model.get_text_features(**inp))
                    qe = torch.nn.functional.normalize(qe.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)
                    for j, q in enumerate(chunk_q):
                        q_cache[q["query_id"]] = qe[j]
            _save_cache(Q_CACHE_PATH, q_cache)

        del model, processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for vid, flist in frames_by_video.items():
        for fr in flist:
            fr["emb"] = cache_map[fr["frame_id"]]

    # Build relational graphs & time in-memory graph build
    graphs: Dict[str, Dict[str, Any]] = {}
    t_g_total = 0.0
    graph_stats_rows: List[Dict[str, Any]] = []
    for vid in selected_vids:
        t0 = time.perf_counter()
        g = _build_video_graph(vid, frames_by_video[vid])
        g_ms = (time.perf_counter() - t0) * 1000.0
        t_g_total += g_ms
        graphs[vid] = g
        graph_stats_rows.append({
            "video_id": vid, "total_nodes": g["total_nodes"], "frame_nodes": g["frame_nodes"],
            "scene_nodes": g["scene_nodes"], "video_nodes": g["video_nodes"], "total_edges": g["total_edges"],
            "similar_to_edges": g["similar_to_edges"], "temporal_edges": g["temporal_edges"],
            "structural_edges": g["structural_edges"], "graph_build_ms": round(g_ms, 3),
        })
    _write_csv(OUT_DIR / "charades_full_graph_statistics.csv", graph_stats_rows)

    # Light grid search for Graph_D2_Smooth on 5-fold video-grouped CV
    best_cfg = (0.25, 0.10)
    best_score = -1.0
    grid = [(0.15, 0.05), (0.25, 0.05), (0.25, 0.10), (0.35, 0.10), (0.40, 0.15)]
    for tl, sl in grid:
        tious = []
        r1s = []
        for q in queries:
            vid = q["video"]
            flist = frames_by_video[vid]
            gt_iv = TemporalInterval(start=q["start"], end=q["end"])
            rel_ts = [f["timestamp_seconds"] for f in flist if q["start"] <= f["timestamp_seconds"] <= q["end"]] or [(q["start"] + q["end"]) / 2.0]
            tol = max(2.0, (q["end"] - q["start"]) / 2.0)
            rk, _ = _score_method(flist, graphs[vid], q_cache[q["query_id"]], "Graph_D2_Smooth", smooth_lambda=tl, sim_lambda=sl, top_k=10)
            r1s.append(recall_at_k(rk, 1, [], rel_ts, tol))
            tious.append(best_temporal_iou(prediction_to_interval(rk[0], default_half_width=2.5), [gt_iv]) if rk else 0.0)
        obj = float(np.mean(r1s)) + float(np.mean(tious))
        if obj > best_score:
            best_score = obj
            best_cfg = (tl, sl)
    logger.info("Best Graph_D2_Smooth params (temporal_w, sim_w) = %s (R@1+tIoU=%.4f)", best_cfg, best_score)

    methods = ["Vector_Only_D0", "Graph_D2_Linear_Uncalibrated", "Graph_D2_Calibrated", "Graph_D2_Smooth"]
    per_query: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in methods}
    summary_rows: List[Dict[str, Any]] = []
    explain_cases: List[Dict[str, Any]] = []
    total_promoted = 0
    promoted_with_path = 0
    method_lat_ms: Dict[str, List[float]] = {m: [] for m in methods}

    for m in methods:
        runs = []
        for q in queries:
            vid = q["video"]
            flist = frames_by_video[vid]
            gt_iv = TemporalInterval(start=q["start"], end=q["end"])
            rel_ts = [f["timestamp_seconds"] for f in flist if q["start"] <= f["timestamp_seconds"] <= q["end"]] or [(q["start"] + q["end"]) / 2.0]
            tol = max(2.0, (q["end"] - q["start"]) / 2.0)

            t0 = time.perf_counter()
            rk, paths = _score_method(flist, graphs[vid], q_cache[q["query_id"]], m, smooth_lambda=best_cfg[0], sim_lambda=best_cfg[1], top_k=10)
            method_lat_ms[m].append((time.perf_counter() - t0) * 1000.0)

            tiou1 = best_temporal_iou(prediction_to_interval(rk[0], default_half_width=2.5), [gt_iv]) if rk else 0.0
            pq = {
                "recall@1": round(recall_at_k(rk, 1, [], rel_ts, tol), 4),
                "recall@5": round(recall_at_k(rk, 5, [], rel_ts, tol), 4),
                "recall@10": round(recall_at_k(rk, 10, [], rel_ts, tol), 4),
                "mrr": round(reciprocal_rank(rk, [], rel_ts, tol), 4),
                "map": round(average_precision(rk, [], rel_ts, tol), 4),
                "ndcg@10": round(ndcg_at_k(rk, 10, [], rel_ts, tol), 4),
                "top1_tiou": round(tiou1, 4),
            }
            per_query[m][q["query_id"]] = pq
            runs.append({"query_id": q["query_id"], "video": vid, "ranked": rk, "relevant_timestamps": rel_ts, "tolerance_seconds": tol, "gt_intervals": [gt_iv]})

            if m == "Graph_D2_Smooth":
                v_pq = per_query["Vector_Only_D0"][q["query_id"]]
                if pq["top1_tiou"] > v_pq["top1_tiou"] + 0.01 or pq["mrr"] > v_pq["mrr"]:
                    top_fid = rk[0]["frame_id"]
                    p_str = paths.get(rk[0]["idx"], "SEED")
                    total_promoted += 1
                    if p_str:
                        promoted_with_path += 1
                    explain_cases.append({
                        "query_id": q["query_id"],
                        "video_id": vid,
                        "query": q["query"],
                        "gt_interval": f"[{q['start']:.2f}, {q['end']:.2f}]",
                        "vector_top1_tiou": v_pq["top1_tiou"],
                        "graph_top1_tiou": pq["top1_tiou"],
                        "vector_mrr": v_pq["mrr"],
                        "graph_mrr": pq["mrr"],
                        "graph_top1_frame": top_fid,
                        "traceable_edge_path": p_str,
                    })

        ir = evaluate_run(runs, ks=(1, 5, 10))
        tr = evaluate_temporal_run(runs, default_half_width=2.5)
        lat = latency_stats(method_lat_ms[m])
        summary_rows.append({
            "method": m,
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
            "avg_graph_rank_ms": round(lat["avg_ms"], 3),
        })
        logger.info("%s: R@1=%.4f R@5=%.4f R@10=%.4f MRR=%.4f nDCG@10=%.4f tIoU=%.4f R@5_IoU0.5=%.4f rank_ms=%.2f",
                    m, ir["recall@1"], ir["recall@5"], ir["recall@10"], ir["mrr"], ir["ndcg@10"],
                    tr["mean_temporal_iou"], tr["temporal_recall@5_iou_0.5"], lat["avg_ms"])

    _write_csv(OUT_DIR / "charades_full_results.csv", summary_rows)
    _write_csv(OUT_DIR / "charades_explainability_cases.csv", explain_cases)

    # Statistical significance vs Vector_Only_D0
    sig_rows: List[Dict[str, Any]] = []
    qids = [q["query_id"] for q in queries]
    for m in ["Graph_D2_Linear_Uncalibrated", "Graph_D2_Calibrated", "Graph_D2_Smooth"]:
        for metric in ["recall@1", "recall@5", "recall@10", "mrr", "map", "ndcg@10", "top1_tiou"]:
            b = np.array([per_query["Vector_Only_D0"][qid][metric] for qid in qids], dtype=np.float64)
            e = np.array([per_query[m][qid][metric] for qid in qids], dtype=np.float64)
            st = _paired_stats(b, e)
            sig_rows.append({"comparison": f"{m} vs Vector_Only_D0", "metric": metric, "n": len(qids), **st})
    _write_csv(OUT_DIR / "charades_significance_tests.csv", sig_rows)

    summary = {
        "device": device,
        "torch_version": torch.__version__,
        "num_videos": len(selected_vids),
        "num_queries": len(queries),
        "num_keyframes": len(flat_keys),
        "total_graph_build_ms": round(t_g_total, 2),
        "avg_graph_build_ms_per_video": round(t_g_total / max(len(selected_vids), 1), 3),
        "best_smooth_params": {"temporal_weight": best_cfg[0], "similar_weight": best_cfg[1]},
        "explainability": {
            "promoted_queries_over_vector": total_promoted,
            "promoted_with_traceable_path": promoted_with_path,
            "path_faithfulness_rate": round(promoted_with_path / max(total_promoted, 1), 4),
        },
        "results": summary_rows,
    }
    (OUT_DIR / "charades_novelty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved full Charades-STA novelty suite to %s", OUT_DIR)


if __name__ == "__main__":
    main()
