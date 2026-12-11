"""Enhancement 3: Vision-language encoder comparison on the identical 7-video corpus (261 keyframes, 23 queries)."""
from __future__ import annotations

import argparse
import csv
import gc
import json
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
    recall_at_k,
    reciprocal_rank,
)

VIDEOS_DIR = REPO_ROOT / "experiments" / "datasets" / "videos"
ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "05_Model_Comparison"

MODELS = [
    "openai/clip-vit-large-patch14",
    "google/siglip-so400m-patch14-384",
    "google/siglip2-so400m-patch14-384",
]

UNAVAILABLE_VIDEO_BASELINES = [
    ("VideoCLIP", "PENDING", "Checkpoint and fairseq/video-text dependencies unavailable in offline environment"),
    ("X-CLIP", "PENDING", "Video-temporal checkpoint (microsoft/xclip-*) not present in local offline HF cache"),
    ("Frozen-in-Time", "PENDING", "Checkpoint and upstream repository dependencies unavailable in offline environment"),
]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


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


def _evaluate_model(
    model_name: str,
    frames_by_video: Dict[str, List[Tuple[int, float, Image.Image]]],
    queries: List[Dict[str, Any]],
    device: str,
    status_label: str = "EVALUATED",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    print(f"\n=== Evaluating {model_name} on {device} ===")
    t_load0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    load_s = time.perf_counter() - t_load0

    # Flatten all 261 frames
    flat_meta: List[Tuple[str, int, float]] = []
    flat_imgs: List[Image.Image] = []
    for fname, flist in frames_by_video.items():
        for fnum, ts, img in flist:
            flat_meta.append((fname, fnum, ts))
            flat_imgs.append(img)

    # Encode all keyframes in batches
    batch_size = 16
    emb_chunks: List[np.ndarray] = []
    t_img0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(flat_imgs), batch_size):
            batch = flat_imgs[i : i + batch_size]
            inputs = processor(images=batch, return_tensors="pt").to(device)
            emb = _as_tensor(model.get_image_features(**inputs))
            emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
            emb_chunks.append(emb.cpu().numpy())
    img_encode_s = time.perf_counter() - t_img0
    all_frame_embs = np.vstack(emb_chunks)
    emb_dim = int(all_frame_embs.shape[1])

    # Index frame embeddings by video
    video_frames_idx: Dict[str, List[int]] = {}
    for idx, (fname, _, _) in enumerate(flat_meta):
        video_frames_idx.setdefault(fname, []).append(idx)

    # Evaluate 23 queries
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
            q_emb = _as_tensor(model.get_text_features(**t_in))
            q_emb = torch.nn.functional.normalize(q_emb, p=2, dim=-1)
            q_vec = q_emb.cpu().numpy()[0]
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

    for run in runs:
        ranked = run["ranked"]
        ts = run["relevant_timestamps"]
        tol = float(run["tolerance_seconds"])
        per_query_rows.append({
            "model_name": model_name,
            "query_id": run["query_id"],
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
        "model_load_time_s": round(load_s, 3),
        "total_image_encode_s": round(img_encode_s, 3),
        "ms_per_frame": round((img_encode_s / max(len(flat_imgs), 1)) * 1000.0, 2),
        "avg_text_encode_ms": round(float(np.mean(text_latencies_ms)), 2),
        "avg_query_latency_ms": round(lat_summary["avg_ms"], 2),
        "p95_query_latency_ms": round(lat_summary["p95_ms"], 2),
        "recall@1": round(agg["recall@1"], 4),
        "recall@5": round(agg["recall@5"], 4),
        "recall@10": round(agg["recall@10"], 4),
        "mrr": round(agg["mrr"], 4),
        "map": round(agg["map"], 4),
        "ndcg@10": round(agg["ndcg@10"], 4),
        "status": status_label,
    }

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row, per_query_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-videos", type=int, default=0, help="Limit number of videos for reduced workload")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    video_files = sorted(VIDEOS_DIR.glob("*.mp4"))
    status_label = "EVALUATED"
    if args.limit_videos and args.limit_videos < len(video_files):
        video_files = video_files[: args.limit_videos]
        status_label = f"REDUCED ({len(video_files)}/7 videos)"
    allowed_videos = {vf.name for vf in video_files}
    frames_by_video: Dict[str, List[Tuple[int, float, Image.Image]]] = {}
    total_kf = 0
    for vf in video_files:
        extracted = extract_adaptive_keyframes(str(vf))
        pil_list = []
        for fnum, ts, bgr in extracted:
            rgb = bgr[:, :, ::-1]
            pil_list.append((fnum, ts, Image.fromarray(rgb)))
        frames_by_video[vf.name] = pil_list
        total_kf += len(pil_list)
    print(f"Extracted {total_kf} baseline keyframes across {len(video_files)} videos.")

    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
        ann_data = json.load(f)

    queries: List[Dict[str, Any]] = []
    for fname, q_list in ann_data["videos"].items():
        if fname not in allowed_videos:
            continue
        for q in q_list:
            queries.append({
                "id": q["id"],
                "video_filename": fname,
                "query": q["query"],
                "timestamps": q["timestamps"],
                "tolerance_seconds": q.get("tolerance_seconds", 2.0),
            })

    encoder_rows: List[Dict[str, Any]] = []
    all_pq_rows: List[Dict[str, Any]] = []
    enc_csv = OUT_DIR / "encoder_comparison.csv"
    pq_csv = OUT_DIR / "per_query_encoder_comparison.csv"
    done_models: set[str] = set()
    if enc_csv.exists():
        with open(enc_csv, "r", encoding="utf-8", newline="") as f:
            encoder_rows = list(csv.DictReader(f))
            done_models = {r["model_name"] for r in encoder_rows if r.get("model_name")}
    if pq_csv.exists():
        with open(pq_csv, "r", encoding="utf-8", newline="") as f:
            all_pq_rows = list(csv.DictReader(f))

    for m in MODELS:
        if m in done_models:
            print(f"  Skipping {m} (already saved in {enc_csv})")
            continue
        row, pq_rows = _evaluate_model(m, frames_by_video, queries, device, status_label=status_label)
        encoder_rows.append(row)
        all_pq_rows.extend(pq_rows)
        _write_csv(enc_csv, encoder_rows)
        _write_csv(pq_csv, all_pq_rows)
        print(
            f"  {m}: R@1={row['recall@1']:.4f}, R@5={row['recall@5']:.4f}, "
            f"R@10={row['recall@10']:.4f}, MRR={row['mrr']:.4f}, MAP={row['map']:.4f}, "
            f"nDCG@10={row['ndcg@10']:.4f}, ms/frame={row['ms_per_frame']}"
        )

    baseline_rows: List[Dict[str, Any]] = []
    for r in encoder_rows:
        baseline_rows.append({
            "model_name": r["model_name"],
            "modality": "Image-Text Dual Encoder",
            "status": r["status"],
            "embedding_dim": r["embedding_dim"],
            "recall@1": r["recall@1"],
            "recall@5": r["recall@5"],
            "recall@10": r["recall@10"],
            "mrr": r["mrr"],
            "map": r["map"],
            "ndcg@10": r["ndcg@10"],
            "avg_query_latency_ms": r["avg_query_latency_ms"],
            "notes": f"Evaluated on {r['num_keyframes']} keyframes, {r['num_queries']} queries ({r['device']})",
        })
    for name, status, notes in UNAVAILABLE_VIDEO_BASELINES:
        baseline_rows.append({
            "model_name": name,
            "modality": "Video-Text Encoder",
            "status": status,
            "embedding_dim": "N/A",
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
    print(f"Saved model comparison outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
