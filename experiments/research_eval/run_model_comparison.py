"""Enhancement 3: Vision-language encoder comparison on the identical 7-video corpus (261 keyframes, 23 queries)."""
from __future__ import annotations

import argparse
import csv
import ctypes
import gc
import json
import logging
import os
import platform
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image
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

VIDEOS_DIR = REPO_ROOT / "experiments" / "datasets" / "videos"
ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
CACHE_DIR = REPO_ROOT / "experiments" / "research_eval"
SIGLIP2_PREBUILT_CACHE = CACHE_DIR / "cache_siglip2_frames.npz"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "05_Model_Comparison"

MODELS = [
    "openai/clip-vit-large-patch14",
    "google/siglip-so400m-patch14-384",
    "google/siglip2-so400m-patch14-384",
]

UNAVAILABLE_VIDEO_BASELINES = [
    ("VideoCLIP", "SKIPPED", "Checkpoint and fairseq/video-text dependencies unavailable in offline environment"),
    ("X-CLIP", "SKIPPED", "Video-temporal checkpoint (microsoft/xclip-*) not present in local offline HF cache"),
    ("Frozen-in-Time", "SKIPPED", "Checkpoint and upstream repository dependencies unavailable in offline environment"),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("model_comparison")


def _peak_rss_mb() -> Optional[float]:
    """Return process peak resident memory in MB without requiring psutil."""
    try:
        if os.name == "nt":
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
        else:
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return round(usage / 1024.0, 2)
    except Exception:
        return None
    return None


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _model_cache_path(model_name: str) -> Path:
    if model_name == "google/siglip2-so400m-patch14-384" and SIGLIP2_PREBUILT_CACHE.exists():
        return SIGLIP2_PREBUILT_CACHE
    slug = model_name.replace("/", "__").replace("-", "_")
    return CACHE_DIR / f"cache_{slug}_frames.npz"


def _load_cache(cache_path: Path) -> Dict[str, np.ndarray]:
    if not cache_path.exists():
        return {}
    try:
        with np.load(cache_path, allow_pickle=False) as npz:
            return {str(k): npz[k].astype(np.float32) for k in npz.files}
    except Exception as exc:
        logger.warning("Failed to load cache %s: %s", cache_path, exc)
        return {}


def _save_cache(cache_path: Path, cache_map: Dict[str, np.ndarray]) -> None:
    if not cache_map:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp_path, **cache_map)
    tmp_path.replace(cache_path)


def _as_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    pooler = getattr(out, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    raise TypeError(f"Unexpected embedding output type: {type(out).__name__}")


def _text_padding_kwargs(model: Any, processor: Any) -> Dict[str, Any]:
    text_config = getattr(model.config, "text_config", None)
    max_len = getattr(text_config, "max_position_embeddings", None)
    if not max_len:
        max_len = getattr(model.config, "max_position_embeddings", None)
    if not max_len:
        max_len = getattr(processor.tokenizer, "model_max_length", None)
    if not max_len or max_len > 10000:
        return {"padding": True, "truncation": True}
    return {"padding": "max_length", "max_length": int(max_len), "truncation": True}


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return "cpu"
    return requested


def _encode_images_with_cache(
    model_name: str,
    model: Any,
    processor: Any,
    flat_meta: List[Tuple[str, int, float]],
    flat_imgs: List[Image.Image],
    device: str,
    batch_size: int,
    use_amp: bool,
    use_cache: bool,
    checkpoint_every_batches: int = 2,
) -> Tuple[np.ndarray, float, int]:
    """Encode frames with batching, OOM backoff, and incremental .npz caching."""
    cache_path = _model_cache_path(model_name)
    cache_map = _load_cache(cache_path) if use_cache else {}

    keys = [f"{fname}::{fnum}" for fname, fnum, _ in flat_meta]
    missing_indices = [i for i, k in enumerate(keys) if k not in cache_map]
    cache_hits = len(keys) - len(missing_indices)
    logger.info(
        "%s: %d/%d frames cached (%d to encode)",
        model_name,
        cache_hits,
        len(keys),
        len(missing_indices),
    )

    t_img0 = time.perf_counter()
    if missing_indices:
        cur_bs = max(1, batch_size)
        idx_pos = 0
        batches_done = 0
        total_missing = len(missing_indices)
        while idx_pos < total_missing:
            chunk_indices = missing_indices[idx_pos : idx_pos + cur_bs]
            batch_imgs = [flat_imgs[i] for i in chunk_indices]
            try:
                with torch.inference_mode():
                    inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
                    if use_amp and device == "cuda":
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            emb = _as_tensor(model.get_image_features(**inputs))
                    else:
                        emb = _as_tensor(model.get_image_features(**inputs))
                    emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
                    embs_np = emb.cpu().numpy().astype(np.float32)

                for j, orig_idx in enumerate(chunk_indices):
                    cache_map[keys[orig_idx]] = embs_np[j]

                idx_pos += len(chunk_indices)
                batches_done += 1
                if batches_done % max(1, checkpoint_every_batches) == 0 or idx_pos >= total_missing:
                    if use_cache:
                        _save_cache(cache_path, cache_map)
                    logger.info(
                        "  %s image progress: %d/%d new frames (bs=%d, elapsed=%.1fs)",
                        model_name,
                        idx_pos,
                        total_missing,
                        cur_bs,
                        time.perf_counter() - t_img0,
                    )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cur_bs = max(1, cur_bs // 2)
                    logger.warning("%s OOM encountered; reducing batch_size to %d", model_name, cur_bs)
                    continue
                raise

    img_encode_s = time.perf_counter() - t_img0
    all_frame_embs = np.vstack([cache_map[k] for k in keys])
    return all_frame_embs, img_encode_s, cache_hits


def _evaluate_model(
    model_name: str,
    frames_by_video: Dict[str, List[Tuple[int, float, Image.Image]]],
    queries: List[Dict[str, Any]],
    device: str,
    batch_size: int,
    use_amp: bool,
    use_cache: bool,
    status_label: str,
    notes: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    logger.info("=== Evaluating %s on %s (batch_size=%d, amp=%s) ===", model_name, device, batch_size, use_amp)
    t_total0 = time.perf_counter()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    load_s = time.perf_counter() - t_load0

    flat_meta: List[Tuple[str, int, float]] = []
    flat_imgs: List[Image.Image] = []
    for fname, flist in frames_by_video.items():
        for fnum, ts, img in flist:
            flat_meta.append((fname, fnum, ts))
            flat_imgs.append(img)

    all_frame_embs, img_encode_s, cache_hits = _encode_images_with_cache(
        model_name=model_name,
        model=model,
        processor=processor,
        flat_meta=flat_meta,
        flat_imgs=flat_imgs,
        device=device,
        batch_size=batch_size,
        use_amp=use_amp,
        use_cache=use_cache,
    )
    emb_dim = int(all_frame_embs.shape[1])

    video_frames_idx: Dict[str, List[int]] = {}
    for idx, (fname, _, _) in enumerate(flat_meta):
        video_frames_idx.setdefault(fname, []).append(idx)

    text_kwargs = _text_padding_kwargs(model, processor)
    runs: List[Dict[str, Any]] = []
    text_latencies_ms: List[float] = []
    query_latencies_ms: List[float] = []
    per_query_rows: List[Dict[str, Any]] = []

    for q in queries:
        t_q0 = time.perf_counter()
        t_txt0 = time.perf_counter()
        with torch.inference_mode():
            t_in = processor(text=[q["query"]], return_tensors="pt", **text_kwargs).to(device)
            if use_amp and device == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    q_emb = _as_tensor(model.get_text_features(**t_in))
            else:
                q_emb = _as_tensor(model.get_text_features(**t_in))
            q_emb = torch.nn.functional.normalize(q_emb.float(), p=2, dim=-1)
            q_vec = q_emb.cpu().numpy().astype(np.float32)[0]
        t_txt_ms = (time.perf_counter() - t_txt0) * 1000.0
        text_latencies_ms.append(t_txt_ms)

        idxs = video_frames_idx[q["video_filename"]]
        v_embs = all_frame_embs[idxs]
        scores = v_embs @ q_vec
        order = np.argsort(-scores)

        ranked_items = []
        for pos in order:
            g_idx = idxs[int(pos)]
            fname, fnum, ts = flat_meta[g_idx]
            ranked_items.append({
                "frame_id": f"{fname}:{fnum}",
                "timestamp_seconds": float(ts),
                "score": float(scores[pos]),
            })
        q_ms = (time.perf_counter() - t_q0) * 1000.0
        query_latencies_ms.append(q_ms)

        runs.append({
            "query_id": q["id"],
            "ranked": ranked_items,
            "relevant_timestamps": q["timestamps"],
            "tolerance_seconds": q["tolerance_seconds"],
        })

    agg = evaluate_run(runs, ks=(1, 5, 10))
    lat_summary = latency_stats(query_latencies_ms)
    total_infer_s = time.perf_counter() - t_total0
    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device == "cuda" and torch.cuda.is_available()
        else _peak_rss_mb()
    )

    for run in runs:
        ranked = run["ranked"]
        ts = run["relevant_timestamps"]
        tol = float(run["tolerance_seconds"])
        per_query_rows.append({
            "model_name": model_name,
            "query_id": run["query_id"],
            "precision@1": round(precision_at_k(ranked, 1, [], ts, tol), 4),
            "precision@5": round(precision_at_k(ranked, 5, [], ts, tol), 4),
            "precision@10": round(precision_at_k(ranked, 10, [], ts, tol), 4),
            "recall@1": round(recall_at_k(ranked, 1, [], ts, tol), 4),
            "recall@5": round(recall_at_k(ranked, 5, [], ts, tol), 4),
            "recall@10": round(recall_at_k(ranked, 10, [], ts, tol), 4),
            "mrr": round(reciprocal_rank(ranked, [], ts, tol), 4),
            "map": round(average_precision(ranked, [], ts, tol), 4),
            "ndcg@10": round(ndcg_at_k(ranked, 10, [], ts, tol), 4),
        })

    row = {
        "model_name": model_name,
        "embedding_dim": emb_dim,
        "device": device,
        "num_keyframes": len(flat_imgs),
        "num_queries": len(queries),
        "cache_hits": cache_hits,
        "model_load_time_s": round(load_s, 3),
        "total_image_encode_s": round(img_encode_s, 3),
        "ms_per_frame": round((img_encode_s / max(len(flat_imgs) - cache_hits, 1)) * 1000.0, 2)
        if len(flat_imgs) > cache_hits
        else 0.0,
        "avg_text_encode_ms": round(float(np.mean(text_latencies_ms)), 2),
        "avg_query_latency_ms": round(lat_summary["avg_ms"], 2),
        "p95_query_latency_ms": round(lat_summary["p95_ms"], 2),
        "total_inference_time_s": round(total_infer_s, 3),
        "peak_memory_mb": peak_mem_mb if peak_mem_mb is not None else "N/A",
        "precision@1": round(agg["precision@1"], 4),
        "precision@5": round(agg["precision@5"], 4),
        "precision@10": round(agg["precision@10"], 4),
        "recall@1": round(agg["recall@1"], 4),
        "recall@5": round(agg["recall@5"], 4),
        "recall@10": round(agg["recall@10"], 4),
        "mrr": round(agg["mrr"], 4),
        "map": round(agg["map"], 4),
        "ndcg@10": round(agg["ndcg@10"], 4),
        "status": status_label,
        "notes": notes,
    }

    exec_entry = {
        "model_name": model_name,
        "device": device,
        "batch_size": batch_size,
        "amp_enabled": use_amp and device == "cuda",
        "num_keyframes": len(flat_imgs),
        "cache_hits": cache_hits,
        "num_queries": len(queries),
        "model_load_time_s": round(load_s, 3),
        "image_encode_s": round(img_encode_s, 3),
        "total_time_s": round(total_infer_s, 3),
        "peak_memory_mb": peak_mem_mb if peak_mem_mb is not None else "N/A",
        "status": status_label,
        "error": "",
    }

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row, per_query_rows, exec_entry


def _write_baseline_and_summary(
    encoder_rows: List[Dict[str, Any]],
    exec_rows: List[Dict[str, Any]],
    device: str,
    args: argparse.Namespace,
) -> None:
    baseline_rows: List[Dict[str, Any]] = []
    for r in encoder_rows:
        baseline_rows.append({
            "model_name": r["model_name"],
            "modality": "Image-Text Dual Encoder",
            "status": r["status"],
            "embedding_dim": r["embedding_dim"],
            "precision@1": r.get("precision@1", "N/A"),
            "precision@5": r.get("precision@5", "N/A"),
            "precision@10": r.get("precision@10", "N/A"),
            "recall@1": r["recall@1"],
            "recall@5": r["recall@5"],
            "recall@10": r["recall@10"],
            "mrr": r["mrr"],
            "map": r["map"],
            "ndcg@10": r["ndcg@10"],
            "avg_query_latency_ms": r["avg_query_latency_ms"],
            "notes": r.get("notes", f"Evaluated on {r['num_keyframes']} keyframes, {r['num_queries']} queries ({r['device']})"),
        })
    for name, status, notes in UNAVAILABLE_VIDEO_BASELINES:
        baseline_rows.append({
            "model_name": name,
            "modality": "Video-Text Encoder",
            "status": status,
            "embedding_dim": "N/A",
            "precision@1": "N/A",
            "precision@5": "N/A",
            "precision@10": "N/A",
            "recall@1": "N/A",
            "recall@5": "N/A",
            "recall@10": "N/A",
            "mrr": "N/A",
            "map": "N/A",
            "ndcg@10": "N/A",
            "avg_query_latency_ms": "N/A",
            "notes": notes,
        })
    _write_csv(OUT_DIR / "baseline_comparison.csv", baseline_rows)
    _write_csv(OUT_DIR / "model_execution_log.csv", exec_rows)

    summary = {
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device_used": device,
        },
        "config": {
            "batch_size": args.batch_size,
            "amp": args.amp,
            "use_cache": not args.no_cache,
            "limit_videos": args.limit_videos,
            "limit_frames": args.limit_frames,
            "limit_queries": args.limit_queries,
        },
        "models": encoder_rows,
        "execution_log": exec_rows,
    }
    (OUT_DIR / "model_comparison_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhancement 3: Vision-language encoder comparison.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--amp", action="store_true", default=True, help="Use FP16 autocast on CUDA")
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--no-cache", action="store_true", help="Disable .npz frame embedding cache")
    parser.add_argument("--no-resume", action="store_true", help="Re-evaluate models already marked COMPLETED")
    parser.add_argument("--models", type=str, default="", help="Comma-separated subset of model names")
    parser.add_argument("--limit-videos", type=int, default=0, help="Limit number of videos")
    parser.add_argument("--limit-frames", type=int, default=0, help="Limit total keyframes across videos")
    parser.add_argument("--limit-queries", type=int, default=0, help="Limit total queries")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    target_models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else MODELS

    video_files = sorted(VIDEOS_DIR.glob("*.mp4"))
    is_reduced = False
    if args.limit_videos and args.limit_videos < len(video_files):
        video_files = video_files[: args.limit_videos]
        is_reduced = True
    allowed_videos = {vf.name for vf in video_files}

    frames_by_video: Dict[str, List[Tuple[int, float, Image.Image]]] = {}
    total_kf = 0
    for vf in video_files:
        extracted = extract_adaptive_keyframes(str(vf))
        pil_list = []
        for fnum, ts, bgr in extracted:
            if args.limit_frames and total_kf >= args.limit_frames:
                is_reduced = True
                break
            rgb = bgr[:, :, ::-1]
            pil_list.append((fnum, ts, Image.fromarray(rgb)))
            total_kf += 1
        if pil_list:
            frames_by_video[vf.name] = pil_list
        if args.limit_frames and total_kf >= args.limit_frames:
            break
    logger.info("Prepared %d keyframes across %d videos.", total_kf, len(frames_by_video))

    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
        ann_data = json.load(f)

    queries: List[Dict[str, Any]] = []
    for fname, q_list in ann_data["videos"].items():
        if fname not in frames_by_video:
            continue
        for q in q_list:
            queries.append({
                "id": q["id"],
                "video_filename": fname,
                "query": q["query"],
                "timestamps": q["timestamps"],
                "tolerance_seconds": q.get("tolerance_seconds", 2.0),
            })
    if args.limit_queries and args.limit_queries < len(queries):
        queries = queries[: args.limit_queries]
        is_reduced = True

    status_label = "PARTIAL" if is_reduced else "COMPLETED"
    notes = (
        f"Reduced workload ({len(frames_by_video)}/7 videos, {total_kf} frames, {len(queries)} queries)"
        if is_reduced
        else f"Full corpus ({len(frames_by_video)}/7 videos, {total_kf} frames, {len(queries)} queries)"
    )

    enc_csv = OUT_DIR / "encoder_comparison.csv"
    pq_csv = OUT_DIR / "per_query_encoder_comparison.csv"
    exec_csv = OUT_DIR / "model_execution_log.csv"

    encoder_rows: List[Dict[str, Any]] = []
    all_pq_rows: List[Dict[str, Any]] = []
    exec_rows: List[Dict[str, Any]] = []
    done_models: set[str] = set()

    if not args.no_resume and enc_csv.exists():
        with open(enc_csv, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                # Only skip models that completed with the full metric schema
                if r.get("status") == "COMPLETED" and "precision@1" in r and not is_reduced:
                    encoder_rows.append(r)
                    done_models.add(r["model_name"])
        if done_models and pq_csv.exists():
            with open(pq_csv, "r", encoding="utf-8", newline="") as f:
                all_pq_rows = [r for r in csv.DictReader(f) if r.get("model_name") in done_models]
        if done_models and exec_csv.exists():
            with open(exec_csv, "r", encoding="utf-8", newline="") as f:
                exec_rows = [r for r in csv.DictReader(f) if r.get("model_name") in done_models]

    for m in target_models:
        if m in done_models:
            logger.info("Skipping %s (already COMPLETED in %s)", m, enc_csv)
            continue
        try:
            row, pq_rows, exec_entry = _evaluate_model(
                model_name=m,
                frames_by_video=frames_by_video,
                queries=queries,
                device=device,
                batch_size=args.batch_size,
                use_amp=args.amp,
                use_cache=not args.no_cache,
                status_label=status_label,
                notes=notes,
            )
            encoder_rows.append(row)
            all_pq_rows.extend(pq_rows)
            exec_rows.append(exec_entry)
            _write_csv(enc_csv, encoder_rows)
            _write_csv(pq_csv, all_pq_rows)
            _write_baseline_and_summary(encoder_rows, exec_rows, device, args)
            logger.info(
                "  %s [%s]: R@1=%.4f R@5=%.4f R@10=%.4f P@5=%.4f MRR=%.4f nDCG@10=%.4f total=%.1fs",
                m,
                status_label,
                row["recall@1"],
                row["recall@5"],
                row["recall@10"],
                row["precision@5"],
                row["mrr"],
                row["ndcg@10"],
                row["total_inference_time_s"],
            )
        except Exception as exc:
            logger.exception("Model %s failed: %s", m, exc)
            exec_rows.append({
                "model_name": m,
                "device": device,
                "batch_size": args.batch_size,
                "amp_enabled": args.amp and device == "cuda",
                "num_keyframes": total_kf,
                "cache_hits": 0,
                "num_queries": len(queries),
                "model_load_time_s": 0.0,
                "image_encode_s": 0.0,
                "total_time_s": 0.0,
                "peak_memory_mb": _peak_rss_mb() or "N/A",
                "status": "FAILED",
                "error": str(exc),
            })
            _write_baseline_and_summary(encoder_rows, exec_rows, device, args)

    logger.info("Saved model comparison outputs to %s", OUT_DIR)


if __name__ == "__main__":
    main()
