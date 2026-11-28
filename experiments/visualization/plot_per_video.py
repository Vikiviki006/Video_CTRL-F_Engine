"""Per-video figures for the seven-video corpus.

Input : experiments/results/per_video_metrics.csv
Outputs (under experiments/results/figures/):

* ``per_video_recall_at_k.png``       Recall@K, one line per video
* ``per_video_metrics.png``           Recall/Precision/NDCG/MRR/MAP per video
* ``per_video_condition_comparison.png``  Recall@10, vector-only vs. graph
* ``per_video_heatmap.png``           video x metric heatmap

Like every other figure script in this package, the data is read from disk and
nothing is hard-coded. A missing column or an unmeasured cell is rendered as a
gap or an explicit N/A, never as a zero.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments.visualization._common import (  # noqa: E402
    add_results_dir_arg,
    finish,
    is_na,
    ks_from_metric_name,
    metric_columns,
    new_figure,
    read_csv,
    results_dir_from,
    to_float,
)

# Seven visually distinct colours, one per test video.
VIDEO_COLORS = [
    "#2563eb",  # blue
    "#dc2626",  # red
    "#16a34a",  # green
    "#d97706",  # amber
    "#7c3aed",  # violet
    "#0891b2",  # cyan
    "#db2777",  # pink
]

CONDITION_DESCRIPTIONS = {
    "A": "vector only (baseline)",
    "B": "vector + temporal",
    "C": "vector + graph",
    "D": "vector + graph + temporal (production)",
}


def _short(name: str, limit: int = 26) -> str:
    stem = Path(str(name)).stem
    return stem if len(stem) <= limit else stem[: limit - 1] + "…"


def _video_rows(rows: List[Dict], condition: str) -> List[Dict]:
    return [r for r in rows if str(r.get("condition")) == condition]


def plot_recall_lines(rows: List[Dict], results_dir: Optional[Path], condition: str = "D"):
    fig, ax = new_figure(figsize=(8.4, 4.8))
    columns = metric_columns(rows, "recall")
    usable = _video_rows(rows, condition)
    if not columns or not usable:
        return finish(
            fig,
            "per_video_recall_at_k.png",
            title=f"Per-video Recall@K — condition {condition}",
            xlabel="K (cut-off)",
            ylabel="Recall@K",
            results_dir=results_dir,
            na_reason="per_video_metrics.csv not present or has no recall@K columns.",
        )

    ks = [float(ks_from_metric_name(c)) for c in columns]
    videos = [r for r in usable if str(r.get("video_id")) != "ALL"]
    for index, row in enumerate(videos):
        ys = [to_float(row.get(c)) for c in columns]
        if all(y is None for y in ys):
            continue
        ax.plot(
            ks,
            ys,
            marker="o",
            linewidth=1.8,
            markersize=5,
            label=_short(row.get("video")),
            color=VIDEO_COLORS[index % len(VIDEO_COLORS)],
        )

    corpus = next((r for r in usable if str(r.get("video_id")) == "ALL"), None)
    if corpus is not None:
        ys = [to_float(corpus.get(c)) for c in columns]
        if any(y is not None for y in ys):
            ax.plot(
                ks,
                ys,
                marker="s",
                linewidth=2.6,
                linestyle="--",
                color="#0f172a",
                label="ALL VIDEOS (corpus mean)",
            )

    ax.set_xticks(ks)
    ax.set_xlabel("K (cut-off)")
    ax.set_ylabel("Recall@K")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.9)
    return finish(
        fig,
        "per_video_recall_at_k.png",
        title=f"Per-video Recall@K — {CONDITION_DESCRIPTIONS.get(condition, condition)}",
        xlabel="K (cut-off)",
        ylabel="Recall@K",
        results_dir=results_dir,
    )


def plot_metric_bars(rows: List[Dict], results_dir: Optional[Path], condition: str = "D"):
    fig, ax = new_figure(figsize=(9.6, 4.8))
    usable = [r for r in _video_rows(rows, condition) if str(r.get("video_id")) != "ALL"]
    metrics = [
        ("recall@10", "Recall@10", "#2563eb"),
        ("precision@10", "Precision@10", "#0ea5e9"),
        ("ndcg@10", "NDCG@10", "#16a34a"),
        ("mrr", "MRR", "#d97706"),
        ("map", "MAP", "#db2777"),
    ]
    if not usable:
        return finish(
            fig,
            "per_video_metrics.png",
            title=f"Per-video metrics — condition {condition}",
            xlabel="video",
            ylabel="metric value",
            results_dir=results_dir,
            na_reason="per_video_metrics.csv not present.",
        )

    labels = [_short(r.get("video"), 20) for r in usable]
    positions = np.arange(len(labels))
    width = 0.15
    for offset, (key, label, colour) in enumerate(metrics):
        values = [to_float(r.get(key)) for r in usable]
        heights = [v if v is not None else 0.0 for v in values]
        bars = ax.bar(
            positions + (offset - 2) * width,
            heights,
            width,
            label=label,
            color=colour,
            alpha=0.9,
        )
        for bar, value in zip(bars, values):
            if value is None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.01,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                    rotation=90,
                    color="#64748b",
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.005,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=5.2,
                    rotation=90,
                )

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("metric value (higher is better)")
    ax.legend(fontsize=8, ncol=5, loc="upper center")
    return finish(
        fig,
        "per_video_metrics.png",
        title=f"Per-video retrieval metrics at K=10 — "
        f"{CONDITION_DESCRIPTIONS.get(condition, condition)}",
        xlabel="video",
        ylabel="metric value (higher is better)",
        results_dir=results_dir,
    )


def plot_condition_comparison(rows: List[Dict], results_dir: Optional[Path]):
    fig, ax = new_figure(figsize=(9.2, 4.6))
    baseline = {str(r.get("video_id")): r for r in _video_rows(rows, "A")}
    graph = {str(r.get("video_id")): r for r in _video_rows(rows, "D")}
    keys = [k for k in graph if k != "ALL"]
    if not keys:
        return finish(
            fig,
            "per_video_condition_comparison.png",
            title="Per-video Recall@10 — vector-only vs. graph",
            xlabel="video",
            ylabel="Recall@10",
            results_dir=results_dir,
            na_reason="per_video_metrics.csv has no condition A/D rows.",
        )

    labels = [_short(graph[k].get("video"), 20) for k in keys]
    positions = np.arange(len(keys))
    width = 0.38
    a_values = [to_float(baseline.get(k, {}).get("recall@10")) for k in keys]
    d_values = [to_float(graph.get(k, {}).get("recall@10")) for k in keys]
    ax.bar(
        positions - width / 2,
        [v if v is not None else 0.0 for v in a_values],
        width,
        label="A — vector only",
        color="#64748b",
    )
    ax.bar(
        positions + width / 2,
        [v if v is not None else 0.0 for v in d_values],
        width,
        label="D — vector + graph + temporal",
        color="#22c55e",
    )
    for x, value in zip(positions - width / 2, a_values):
        if value is not None:
            ax.text(x, value + 0.01, f"{value:.3f}", ha="center", fontsize=7)
    for x, value in zip(positions + width / 2, d_values):
        if value is not None:
            ax.text(x, value + 0.01, f"{value:.3f}", ha="center", fontsize=7)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Recall@10")
    ax.legend(fontsize=8)
    return finish(
        fig,
        "per_video_condition_comparison.png",
        title="Per-video Recall@10 — vector-only baseline vs. graph-aware ranking",
        xlabel="video",
        ylabel="Recall@10",
        results_dir=results_dir,
    )


def plot_heatmap(rows: List[Dict], results_dir: Optional[Path], condition: str = "D"):
    fig, ax = new_figure(figsize=(8.0, 4.8))
    usable = [r for r in _video_rows(rows, condition) if str(r.get("video_id")) != "ALL"]
    metrics = [
        ("recall@10", "Recall@10"),
        ("precision@10", "Precision@10"),
        ("ndcg@10", "NDCG@10"),
        ("hitrate@10", "HitRate@10"),
        ("mrr", "MRR"),
        ("map", "MAP"),
    ]
    if not usable:
        return finish(
            fig,
            "per_video_heatmap.png",
            title=f"Per-video metric heatmap — condition {condition}",
            xlabel="metric",
            ylabel="video",
            results_dir=results_dir,
            na_reason="per_video_metrics.csv not present.",
        )

    matrix = []
    for row in usable:
        matrix.append([to_float(row.get(key)) for key, _ in metrics])
    data = np.array(
        [[np.nan if v is None else v for v in line] for line in matrix], dtype=float
    )

    im = ax.imshow(data, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([label for _, label in metrics], rotation=20, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(usable)))
    ax.set_yticklabels([_short(r.get("video"), 24) for r in usable], fontsize=8)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            text = "N/A" if np.isnan(value) else f"{value:.3f}"
            colour = "white" if not np.isnan(value) and value > 0.55 else "#0f172a"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.5, color=colour)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="metric value")
    return finish(
        fig,
        "per_video_heatmap.png",
        title=f"Per-video metric heatmap — "
        f"{CONDITION_DESCRIPTIONS.get(condition, condition)}",
        xlabel="metric",
        ylabel="video",
        results_dir=results_dir,
    )


def main() -> int:
    parser = add_results_dir_arg(
        argparse.ArgumentParser(prog="plot_per_video", description=__doc__)
    )
    parser.add_argument(
        "--condition",
        default="D",
        choices=sorted(CONDITION_DESCRIPTIONS),
        help="Condition to plot for the single-condition figures.",
    )
    args = parser.parse_args()
    results_dir = results_dir_from(args)

    rows = read_csv("per_video_metrics.csv", results_dir)
    if not rows:
        # Still emit explicit N/A figures, matching the rest of the package.
        for fn in (
            plot_recall_lines,
            plot_metric_bars,
            plot_heatmap,
        ):
            fn(rows, results_dir, args.condition)
        plot_condition_comparison(rows, results_dir)
        print("N/A - per_video_metrics.csv not present")
        return 0

    paths = [
        plot_recall_lines(rows, results_dir, args.condition),
        plot_metric_bars(rows, results_dir, args.condition),
        plot_condition_comparison(rows, results_dir),
        plot_heatmap(rows, results_dir, args.condition),
    ]
    for path in paths:
        print(f"wrote {path}" if path else "N/A - no data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
