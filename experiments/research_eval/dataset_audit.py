"""Audit the existing VideoCtrl-F 7-video evaluation dataset and write manifest/statistics."""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2

REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEOS_DIR = REPO_ROOT / "experiments" / "datasets" / "videos"
ANNOTATIONS_PATH = REPO_ROOT / "experiments" / "datasets" / "evaluation_7videos.annotations.json"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "02_Dataset_Analysis"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(ANNOTATIONS_PATH, "r", encoding="utf-8") as f:
        ann_data = json.load(f)

    videos_ann: Dict[str, List[Dict[str, Any]]] = ann_data.get("videos", {})
    video_files = sorted(VIDEOS_DIR.glob("*.mp4"))

    manifest_rows = []
    processing_log_rows = []
    query_rows = []

    total_duration = 0.0
    total_frames = 0
    total_size_bytes = 0
    total_queries = 0
    total_relevant_timestamps = 0

    for idx, vf in enumerate(video_files, start=1):
        cap = cv2.VideoCapture(str(vf))
        opened = cap.isOpened()
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        cap.release()

        size_bytes = vf.stat().st_size
        q_list = videos_ann.get(vf.name, [])

        # Infer descriptive category from filename (e.g. 01_typing_laptop_35s.mp4 -> typing_laptop)
        stem_parts = vf.stem.split("_")
        category = "_".join(stem_parts[1:-1]) if len(stem_parts) > 2 else vf.stem

        total_duration += duration
        total_frames += frame_count
        total_size_bytes += size_bytes
        total_queries += len(q_list)

        manifest_rows.append({
            "video_index": idx,
            "dataset_name": "VideoCtrlF-7Videos (Custom Evaluation Corpus)",
            "filename": vf.name,
            "relative_path": str(vf.relative_to(REPO_ROOT)).replace("\\", "/"),
            "category": category,
            "duration_seconds": round(duration, 3),
            "fps": round(fps, 3),
            "total_frames": frame_count,
            "resolution": f"{width}x{height}",
            "file_size_bytes": size_bytes,
            "file_size_mb": round(size_bytes / (1024 * 1024), 3),
            "num_queries": len(q_list),
        })

        processing_log_rows.append({
            "filename": vf.name,
            "status": "VALID" if opened and frame_count > 0 else "ERROR",
            "fps_detected": round(fps, 3),
            "frames_detected": frame_count,
            "duration_seconds": round(duration, 3),
            "notes": "Verified via OpenCV VideoCapture",
        })

        for q in q_list:
            ts_list = q.get("timestamps", [])
            total_relevant_timestamps += len(ts_list)
            t_start = min(ts_list) if ts_list else ""
            t_end = max(ts_list) if ts_list else ""
            query_rows.append({
                "query_id": q["id"],
                "video_filename": vf.name,
                "category": category,
                "query_text": q["query"],
                "num_annotated_timestamps": len(ts_list),
                "gt_start_seconds": t_start,
                "gt_end_seconds": t_end,
                "tolerance_seconds": q.get("tolerance_seconds", 2.0),
                "timestamps_json": json.dumps(ts_list),
                "notes": q.get("notes", ""),
            })

    stats_rows = [
        {"metric": "dataset_name", "value": "VideoCtrlF-7Videos (Custom Evaluation Corpus)"},
        {"metric": "num_videos", "value": len(manifest_rows)},
        {"metric": "num_queries", "value": total_queries},
        {"metric": "total_duration_seconds", "value": round(total_duration, 3)},
        {"metric": "mean_duration_seconds", "value": round(total_duration / max(len(manifest_rows), 1), 3)},
        {"metric": "total_raw_frames", "value": total_frames},
        {"metric": "mean_raw_frames_per_video", "value": round(total_frames / max(len(manifest_rows), 1), 2)},
        {"metric": "total_size_mb", "value": round(total_size_bytes / (1024 * 1024), 3)},
        {"metric": "total_annotated_relevant_timestamps", "value": total_relevant_timestamps},
        {"metric": "mean_relevant_timestamps_per_query", "value": round(total_relevant_timestamps / max(total_queries, 1), 2)},
        {"metric": "public_benchmark_status", "value": "Not ActivityNet/Charades-STA/DiDeMo; custom 7-video corpus"},
    ]

    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(OUT_DIR / "dataset_manifest.csv", manifest_rows)
    _write_csv(OUT_DIR / "dataset_statistics.csv", stats_rows)
    _write_csv(OUT_DIR / "query_annotations.csv", query_rows)
    _write_csv(OUT_DIR / "dataset_processing_log.csv", processing_log_rows)
    print(f"Wrote dataset analysis to {OUT_DIR}: {len(manifest_rows)} videos, {len(query_rows)} queries, {total_frames} total frames.")


if __name__ == "__main__":
    main()
