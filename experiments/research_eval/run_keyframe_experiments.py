"""Enhancement 1: Keyframe extraction experiments (fixed thresholds, dynamic Median-MAD, fixed-rate sampling)."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.embedding_service import extract_keyframes_with_method
from app.services.model_service import get_model_service
from experiments.evaluation.metrics import evaluate_run

VIDEOS_DIR = REPO_ROOT / "experiments" / "datasets" / "videos"
ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "03_Keyframe_Experiments"
SAMPLES_DIR = OUT_DIR / "selected_keyframe_samples"
CACHE_PATH = REPO_ROOT / "experiments" / "research_eval" / "cache_siglip2_frames.npz"

METHODS: List[Dict[str, Any]] = [
    {"name": "fixed_0.04", "label": "Fixed Threshold (0.04)", "method": "fixed_threshold", "threshold": 0.04, "group": "threshold_sweep"},
    {"name": "fixed_0.06", "label": "Fixed Threshold (0.06)", "method": "fixed_threshold", "threshold": 0.06, "group": "threshold_sweep"},
    {"name": "fixed_0.08", "label": "Fixed Threshold (0.08, Baseline)", "method": "fixed_threshold", "threshold": 0.08, "group": "threshold_sweep"},
    {"name": "fixed_0.10", "label": "Fixed Threshold (0.10)", "method": "fixed_threshold", "threshold": 0.10, "group": "threshold_sweep"},
    {"name": "fixed_0.12", "label": "Fixed Threshold (0.12)", "method": "fixed_threshold", "threshold": 0.12, "group": "threshold_sweep"},
    {"name": "dynamic_mad", "label": "Dynamic Median-MAD (W=30, lam=2.5)", "method": "dynamic_mad", "threshold": 0.08, "group": "dynamic"},
    {"name": "interval_0.5s", "label": "Fixed-Rate Sampling (0.5s)", "method": "fixed_interval", "sample_interval": 0.5, "group": "sampling"},
    {"name": "interval_1.0s", "label": "Fixed-Rate Sampling (1.0s)", "method": "fixed_interval", "sample_interval": 1.0, "group": "sampling"},
]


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
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
        ann_data = json.load(f)

    video_files = sorted(VIDEOS_DIR.glob("*.mp4"))
    video_raw_frames: Dict[str, int] = {}
    for vf in video_files:
        cap = cv2.VideoCapture(str(vf))
        video_raw_frames[vf.name] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
    total_raw_frames = sum(video_raw_frames.values())

    # Step 1: Extract keyframes for all 8 methods and record exact extraction times
    extractions: Dict[str, Dict[str, List[Tuple[int, float, np.ndarray]]]] = {}
    ext_times: Dict[str, float] = {}
    unique_frames: Dict[Tuple[str, int], np.ndarray] = {}

    for m in METHODS:
        mname = m["name"]
        extractions[mname] = {}
        t0 = time.perf_counter()
        for vf in video_files:
            kwargs = {"method": m["method"]}
            if "threshold" in m:
                kwargs["threshold"] = m["threshold"]
            if "sample_interval" in m:
                kwargs["sample_interval"] = m["sample_interval"]
            frames = extract_keyframes_with_method(str(vf), **kwargs)
            extractions[mname][vf.name] = frames
            for fnum, ts, bgr in frames:
                key = (vf.name, fnum)
                if key not in unique_frames:
                    unique_frames[key] = bgr
        ext_times[mname] = time.perf_counter() - t0
        total_sel = sum(len(v) for v in extractions[mname].values())
        print(f"Extracted {mname}: {total_sel} / {total_raw_frames} frames in {ext_times[mname]:.2f}s")

    # Save sample keyframes for baseline (fixed_0.08) and dynamic_mad (first 3 frames of video 02 and 06)
    for mname in ("fixed_0.08", "dynamic_mad"):
        for vname in ("02_children_bubbles_35s.mp4", "06_breakdance_35s.mp4"):
            for idx, (fnum, ts, bgr) in enumerate(extractions[mname][vname][:4]):
                out_img = SAMPLES_DIR / f"{mname}_{vname.split('_')[0]}_f{fnum:05d}_{ts:.2f}s.jpg"
                cv2.imwrite(str(out_img), cv2.resize(bgr, (320, 180)))

    # Step 2: Encode all unique frames with SigLIP-2 (using disk cache if present)
    cached_embs: Dict[str, np.ndarray] = {}
    if CACHE_PATH.exists():
        data = np.load(CACHE_PATH, allow_pickle=False)
        for k in data.files:
            cached_embs[k] = data[k]
        print(f"Loaded {len(cached_embs)} cached SigLIP-2 frame embeddings.")

    model = get_model_service()
    to_encode: List[Tuple[str, np.ndarray]] = []
    for (vname, fnum), bgr in unique_frames.items():
        ckey = f"{vname}::{fnum}"
        if ckey not in cached_embs:
            to_encode.append((ckey, bgr))

    per_frame_encode_times: List[float] = []
    batch_size = 8
    if to_encode:
        print(f"Encoding {len(to_encode)} unique keyframes with SigLIP-2...")
        for i in range(0, len(to_encode), batch_size):
            batch = to_encode[i : i + batch_size]
            pils = [Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) for _, bgr in batch]
            tb0 = time.perf_counter()
            embs = model.encode_images(pils)
            tb = (time.perf_counter() - tb0) / len(batch)
            for j, (ckey, _) in enumerate(batch):
                cached_embs[ckey] = embs[j].astype(np.float32)
                per_frame_encode_times.append(tb)
        np.savez_compressed(CACHE_PATH, **cached_embs)
        print(f"Saved {len(cached_embs)} frame embeddings to {CACHE_PATH.name}.")

    avg_encode_s_per_frame = (
        float(np.mean(per_frame_encode_times)) if per_frame_encode_times else 2.02
    )

    # Encode all 23 queries once
    queries = []
    for fname, q_list in ann_data["videos"].items():
        for q in q_list:
            q_emb = model.encode_text(q["query"])[0].astype(np.float32)
            queries.append({
                "id": q["id"],
                "video_filename": fname,
                "query": q["query"],
                "timestamps": q["timestamps"],
                "tolerance_seconds": q.get("tolerance_seconds", 2.0),
                "embedding": q_emb,
            })

    # Step 3: Evaluate retrieval for each of the 8 keyframe configurations
    all_rows: List[Dict[str, Any]] = []
    dynamic_per_video_rows: List[Dict[str, Any]] = []

    for m in METHODS:
        mname = m["name"]
        total_sel = sum(len(v) for v in extractions[mname].values())
        reduction_pct = (1.0 - total_sel / max(total_raw_frames, 1)) * 100.0
        est_emb_time_s = total_sel * avg_encode_s_per_frame

        runs_list = []
        for q in queries:
            vframes = extractions[mname][q["video_filename"]]
            if not vframes:
                ranked = []
            else:
                mat = np.stack([cached_embs[f"{q['video_filename']}::{fnum}"] for fnum, _, _ in vframes], axis=0)
                sims = mat @ q["embedding"]
                order = np.argsort(-sims)[:10]
                ranked = [
                    {
                        "frame_id": f"{q['video_filename']}::{vframes[idx][0]}",
                        "timestamp_seconds": float(vframes[idx][1]),
                        "score": float(sims[idx]),
                    }
                    for idx in order
                ]
            runs_list.append({
                "query_id": q["id"],
                "video_filename": q["video_filename"],
                "ranked": ranked,
                "relevant_ids": [],
                "relevant_timestamps": q["timestamps"],
                "tolerance_seconds": q["tolerance_seconds"],
            })

        ir = evaluate_run(runs_list, ks=(1, 5, 10))
        row = {
            "method_id": mname,
            "method_label": m["label"],
            "group": m["group"],
            "original_frames": total_raw_frames,
            "selected_keyframes": total_sel,
            "reduction_percent": round(reduction_pct, 3),
            "extraction_time_s": round(ext_times[mname], 4),
            "embedding_time_s": round(est_emb_time_s, 2),
            "recall@1": round(ir["recall@1"], 4),
            "recall@5": round(ir["recall@5"], 4),
            "recall@10": round(ir["recall@10"], 4),
            "mrr": round(ir["mrr"], 4),
            "map": round(ir["map"], 4),
            "ndcg@10": round(ir["ndcg@10"], 4),
        }
        all_rows.append(row)
        print(f"Evaluated {mname}: keyframes={total_sel}, R@1={row['recall@1']}, R@5={row['recall@5']}, R@10={row['recall@10']}, MRR={row['mrr']}")

        if mname in ("fixed_0.08", "dynamic_mad"):
            for vf in video_files:
                v_sel = len(extractions[mname][vf.name])
                v_raw = video_raw_frames[vf.name]
                v_runs = [r for r in runs_list if r["video_filename"] == vf.name]
                v_ir = evaluate_run(v_runs, ks=(1, 5, 10))
                dynamic_per_video_rows.append({
                    "method_id": mname,
                    "method_label": m["label"],
                    "video_filename": vf.name,
                    "original_frames": v_raw,
                    "selected_keyframes": v_sel,
                    "reduction_percent": round((1.0 - v_sel / max(v_raw, 1)) * 100.0, 3),
                    "recall@1": round(v_ir["recall@1"], 4),
                    "recall@5": round(v_ir["recall@5"], 4),
                    "recall@10": round(v_ir["recall@10"], 4),
                    "mrr": round(v_ir["mrr"], 4),
                    "map": round(v_ir["map"], 4),
                    "ndcg@10": round(v_ir["ndcg@10"], 4),
                })

    _write_csv(OUT_DIR / "threshold_sensitivity.csv", [r for r in all_rows if r["group"] == "threshold_sweep"])
    _write_csv(OUT_DIR / "dynamic_threshold_results.csv", dynamic_per_video_rows)
    _write_csv(OUT_DIR / "sampling_comparison.csv", all_rows)
    print(f"Saved all keyframe experiment CSVs to {OUT_DIR}")


if __name__ == "__main__":
    main()
