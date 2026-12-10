"""Generate all 7 publication-quality PNG charts from saved experiment CSVs."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_BASE = REPO_ROOT / "VideoCtrlF_Research_Outputs"
VIZ_DIR = OUT_BASE / "10_Visualizations"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_keyframe_comparison() -> None:
    rows = _read_csv(OUT_BASE / "03_Keyframe_Experiments" / "sampling_comparison.csv")
    labels = [r["method_id"] for r in rows]
    r5 = [float(r["recall@5"]) for r in rows]
    r10 = [float(r["recall@10"]) for r in rows]
    ndcg = [float(r["ndcg@10"]) for r in rows]
    red = [float(r["reduction_percent"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(labels))
    w = 0.25
    ax1.bar(x - w, r5, w, label="Recall@5", color="#2b6cb0")
    ax1.bar(x, r10, w, label="Recall@10", color="#38a169")
    ax1.bar(x + w, ndcg, w, label="nDCG@10", color="#d69e2e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right")
    ax1.set_ylim(0, 0.9)
    ax1.set_ylabel("Score")
    ax1.set_title("Retrieval Quality by Keyframe Method")
    ax1.legend()

    colors = ["#718096" if r["group"] != "dynamic" else "#e53e3e" for r in rows]
    bars = ax2.bar(x, red, color=colors)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha="right")
    ax2.set_ylim(88, 100)
    ax2.set_ylabel("Frame Reduction (%)")
    ax2.set_title("Frame Reduction Percentage (6,605 Raw Frames)")
    for b, v in zip(bars, red):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "keyframe_comparison.png", dpi=300)
    plt.close(fig)


def plot_threshold_sensitivity() -> None:
    rows = _read_csv(OUT_BASE / "03_Keyframe_Experiments" / "threshold_sensitivity.csv")
    thresh = [float(r["method_id"].split("_")[1]) for r in rows]
    r5 = [float(r["recall@5"]) for r in rows]
    r10 = [float(r["recall@10"]) for r in rows]
    mrr = [float(r["mrr"]) for r in rows]
    ndcg = [float(r["ndcg@10"]) for r in rows]
    kf = [int(r["selected_keyframes"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(thresh, r5, "o-", label="Recall@5", color="#2b6cb0", linewidth=2)
    ax1.plot(thresh, r10, "s-", label="Recall@10", color="#38a169", linewidth=2)
    ax1.plot(thresh, mrr, "^-", label="MRR", color="#805ad5", linewidth=2)
    ax1.plot(thresh, ndcg, "d-", label="nDCG@10", color="#d69e2e", linewidth=2)
    ax1.set_xlabel("Frame-Difference Threshold")
    ax1.set_ylabel("Retrieval Metric")
    ax1.set_ylim(0.3, 0.85)
    ax1.set_xticks(thresh)

    ax2 = ax1.twinx()
    ax2.bar(thresh, kf, width=0.008, alpha=0.2, color="#718096", label="Selected Keyframes")
    ax2.set_ylabel("Selected Keyframes (count)")
    ax2.set_ylim(0, 480)
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
    ax1.set_title("Threshold Sensitivity Sweep (0.04 to 0.12)")

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "threshold_sensitivity.png", dpi=300)
    plt.close(fig)


def plot_model_comparison() -> None:
    rows = _read_csv(OUT_BASE / "05_Model_Comparison" / "encoder_comparison.csv")
    names = [r["model_name"].split("/")[-1] for r in rows]
    r1 = [float(r["recall@1"]) for r in rows]
    r5 = [float(r["recall@5"]) for r in rows]
    r10 = [float(r["recall@10"]) for r in rows]
    mrr = [float(r["mrr"]) for r in rows]
    ndcg = [float(r["ndcg@10"]) for r in rows]
    ms_frame = [float(r["ms_per_frame"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(names))
    w = 0.15
    ax1.bar(x - 2 * w, r1, w, label="Recall@1", color="#4a5568")
    ax1.bar(x - w, r5, w, label="Recall@5", color="#2b6cb0")
    ax1.bar(x, r10, w, label="Recall@10", color="#38a169")
    ax1.bar(x + w, mrr, w, label="MRR", color="#805ad5")
    ax1.bar(x + 2 * w, ndcg, w, label="nDCG@10", color="#d69e2e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right")
    ax1.set_ylim(0, 0.95)
    ax1.set_ylabel("Score")
    ax1.set_title("Vision-Language Encoder Retrieval Performance (261 Keyframes)")
    ax1.legend(fontsize=8)

    bars = ax2.bar(x, ms_frame, color=["#4299e1", "#ed8936", "#48bb78"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right")
    ax2.set_ylabel("Encoding Latency (ms / frame)")
    ax2.set_title("Image Encoding Latency per Keyframe")
    for b, v in zip(bars, ms_frame):
        ax2.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "model_comparison.png", dpi=300)
    plt.close(fig)


def plot_graph_depth_comparison() -> None:
    d_rows = _read_csv(OUT_BASE / "04_Graph_Experiments" / "graph_depth_results.csv")
    r_rows = _read_csv(OUT_BASE / "04_Graph_Experiments" / "graph_reranking_results.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    depths = [int(r["depth"]) for r in d_rows]
    ax1.plot(depths, [float(r["recall@5"]) for r in d_rows], "o-", label="Recall@5", linewidth=2)
    ax1.plot(depths, [float(r["recall@10"]) for r in d_rows], "s-", label="Recall@10", linewidth=2)
    ax1.plot(depths, [float(r["mrr"]) for r in d_rows], "^-", label="MRR", linewidth=2)
    ax1.plot(depths, [float(r["ndcg@10"]) for r in d_rows], "d-", label="nDCG@10", linewidth=2)
    ax1.set_xticks(depths)
    ax1.set_xlabel("Graph Traversal Depth")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0.35, 0.80)
    ax1.set_title("Graph Depth Sweep (Calibrated Reranking)")
    ax1.legend(fontsize=8)

    r_labels = [r["experiment"].replace("_", "\n") for r in r_rows]
    x = np.arange(len(r_labels))
    w = 0.25
    ax2.bar(x - w, [float(r["mrr"]) for r in r_rows], w, label="MRR", color="#805ad5")
    ax2.bar(x, [float(r["map"]) for r in r_rows], w, label="MAP", color="#3182ce")
    ax2.bar(x + w, [float(r["ndcg@10"]) for r in r_rows], w, label="nDCG@10", color="#d69e2e")
    ax2.set_xticks(x)
    ax2.set_xticklabels(r_labels, fontsize=8)
    ax2.set_ylim(0, 0.85)
    ax2.set_ylabel("Score")
    ax2.set_title("Graph Reranking Calibration Comparison (Depth 2)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "graph_depth_comparison.png", dpi=300)
    plt.close(fig)


def plot_ablation_comparison() -> None:
    rows = _read_csv(OUT_BASE / "06_Ablation_Study" / "ablation_results.csv")
    stages = [f"Stage {r['stage']}" for r in rows]
    x = np.arange(len(stages))
    w = 0.18

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 1.5 * w, [float(r["recall@5"]) for r in rows], w, label="Recall@5", color="#2b6cb0")
    ax.bar(x - 0.5 * w, [float(r["recall@10"]) for r in rows], w, label="Recall@10", color="#38a169")
    ax.bar(x + 0.5 * w, [float(r["mrr"]) for r in rows], w, label="MRR", color="#805ad5")
    ax.bar(x + 1.5 * w, [float(r["mean_tiou"]) for r in rows], w, label="Mean tIoU", color="#e53e3e")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Score")
    ax.set_title("5-Stage Ablation Study (A -> B -> C -> D -> E)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "ablation_comparison.png", dpi=300)
    plt.close(fig)


def plot_temporal_localization() -> None:
    rows = _read_csv(OUT_BASE / "07_Temporal_Localization" / "temporal_iou_results.csv")
    labels = [r["method"].replace("_", "\n") for r in rows]
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 1.5 * w, [float(r["mean_tiou"]) for r in rows], w, label="Mean tIoU", color="#e53e3e")
    ax.bar(x - 0.5 * w, [float(r["recall@5_iou_0.3"]) for r in rows], w, label="Recall@5 (IoU>=0.3)", color="#38a169")
    ax.bar(x + 0.5 * w, [float(r["recall@5_iou_0.5"]) for r in rows], w, label="Recall@5 (IoU>=0.5)", color="#3182ce")
    ax.bar(x + 1.5 * w, [float(r["recall@5_iou_0.7"]) for r in rows], w, label="Recall@5 (IoU>=0.7)", color="#805ad5")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Temporal Localization Accuracy: Ungrouped vs. Grouped Intervals")
    ax.legend()

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "temporal_localization.png", dpi=300)
    plt.close(fig)


def plot_scalability_comparison() -> None:
    rows = _read_csv(OUT_BASE / "08_Scalability" / "scalability_results.csv")
    n_vec = [int(r["num_vectors"]) for r in rows]
    ex_avg = [float(r["exact_avg_ms"]) for r in rows]
    hn_avg = [float(r["hnsw_avg_ms"]) for r in rows]
    hn_p95 = [float(r["hnsw_p95_ms"]) for r in rows]
    idx_mb = [float(r["hnsw_index_size_mb"]) for r in rows]
    tbl_mb = [float(r["table_size_mb"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(n_vec, ex_avg, "o-", label="Exact Avg Latency (ms)", color="#e53e3e", linewidth=2)
    ax1.plot(n_vec, hn_avg, "s-", label="HNSW Avg Latency (ms)", color="#38a169", linewidth=2)
    ax1.plot(n_vec, hn_p95, "^--", label="HNSW P95 Latency (ms)", color="#3182ce", linewidth=1.5)
    ax1.set_xscale("log")
    ax1.set_xlabel("Number of 1152-dim Vectors (log scale)")
    ax1.set_ylabel("Query Latency (ms)")
    ax1.set_title("Exact vs. HNSW Query Latency (PostgreSQL 18 + pgvector)")
    ax1.legend(fontsize=8)

    ax2.plot(n_vec, tbl_mb, "o-", label="Table Size (MB)", color="#4a5568", linewidth=2)
    ax2.plot(n_vec, idx_mb, "s-", label="HNSW Index Size (MB)", color="#d69e2e", linewidth=2)
    ax2.set_xscale("log")
    ax2.set_xlabel("Number of 1152-dim Vectors (log scale)")
    ax2.set_ylabel("Storage Size (MB)")
    ax2.set_title("Table & HNSW Index Storage Growth")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "scalability_comparison.png", dpi=300)
    plt.close(fig)


def main() -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    plot_keyframe_comparison()
    plot_threshold_sensitivity()
    plot_model_comparison()
    plot_graph_depth_comparison()
    plot_ablation_comparison()
    plot_temporal_localization()
    plot_scalability_comparison()
    print(f"Generated all 7 charts in {VIZ_DIR}")


if __name__ == "__main__":
    main()
