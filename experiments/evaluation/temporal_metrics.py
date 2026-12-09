"""Temporal localization metrics for VideoCtrl-F.

Frame-level IR metrics (Recall@K, MRR, MAP) evaluate whether retrieved frames
fall within a tolerance of annotated timestamps. Because the application also
returns timestamps and 5-second video segments, this module evaluates
**temporal localization** using Temporal Intersection over Union (tIoU):

    IoU(P, G) = Length(P ∩ G) / Length(P ∪ G)

where ``P = [p_start, p_end]`` is a predicted segment and ``G = [g_start, g_end]``
is a ground-truth segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

DEFAULT_IOU_THRESHOLDS: Tuple[float, ...] = (0.3, 0.5, 0.7)
DEFAULT_CLIP_HALF_WIDTH: float = 2.5  # matches 5.0 s clip generation


@dataclass(frozen=True)
class TemporalInterval:
    """Closed-open temporal segment ``[start, end]`` in seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"Invalid interval [{self.start}, {self.end}]")

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def temporal_iou(pred: TemporalInterval, gt: TemporalInterval) -> float:
    """Compute Temporal Intersection over Union ``Length(P ∩ G) / Length(P ∪ G)``.

    Returns 0.0 when both intervals have zero duration or do not overlap.
    """
    inter_start = max(pred.start, gt.start)
    inter_end = min(pred.end, gt.end)
    intersection = max(0.0, inter_end - inter_start)
    if intersection <= 0.0:
        return 0.0
    union = pred.duration + gt.duration - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def timestamps_to_intervals(
    timestamps: Sequence[float],
    *,
    merge_gap_seconds: float = 3.5,
    half_width_seconds: float = 1.0,
) -> List[TemporalInterval]:
    """Group sorted ground-truth keyframe timestamps into contiguous segments.

    Consecutive timestamps separated by ``<= merge_gap_seconds`` are merged into
    one segment ``[t_first - half_width, t_last + half_width]`` (clamped at 0.0).
    A single isolated timestamp ``t`` becomes ``[max(0, t - half_width), t + half_width]``.
    """
    if not timestamps:
        return []
    ordered = sorted(float(t) for t in timestamps)
    groups: List[List[float]] = [[ordered[0]]]
    for t in ordered[1:]:
        if t - groups[-1][-1] <= merge_gap_seconds:
            groups[-1].append(t)
        else:
            groups.append([t])

    return [
        TemporalInterval(
            start=max(0.0, g[0] - half_width_seconds),
            end=g[-1] + half_width_seconds,
        )
        for g in groups
    ]


def prediction_to_interval(
    item: Any,
    *,
    default_half_width: float = DEFAULT_CLIP_HALF_WIDTH,
) -> Optional[TemporalInterval]:
    """Convert a retrieved result dict into a ``TemporalInterval``.

    Uses explicit ``segment_start`` / ``segment_end`` when present; otherwise
    constructs ``[max(0.0, ts - default_half_width), ts + default_half_width]``
    around ``timestamp_seconds``.
    """
    if not isinstance(item, Mapping):
        return None
    if item.get("segment_start") is not None and item.get("segment_end") is not None:
        s = max(0.0, float(item["segment_start"]))
        e = max(s, float(item["segment_end"]))
        return TemporalInterval(start=s, end=e)
    ts = item.get("timestamp_seconds")
    if ts is None:
        return None
    t = float(ts)
    return TemporalInterval(
        start=max(0.0, t - default_half_width),
        end=t + default_half_width,
    )


def best_temporal_iou(
    pred: TemporalInterval, gt_intervals: Sequence[TemporalInterval]
) -> float:
    """Maximum tIoU between ``pred`` and any ground-truth interval."""
    if not gt_intervals:
        return 0.0
    return max(temporal_iou(pred, gt) for gt in gt_intervals)


def temporal_recall_at_k(
    ranked: Sequence[Any],
    k: int,
    gt_intervals: Sequence[TemporalInterval],
    iou_threshold: float,
    *,
    default_half_width: float = DEFAULT_CLIP_HALF_WIDTH,
) -> float:
    """Fraction of ground-truth segments matched by top-K predictions at ``iou_threshold``.

    Each ground-truth segment is counted at most once. Returns 0.0 when
    ``gt_intervals`` is empty.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not gt_intervals:
        return 0.0

    matched_gt = set()
    for item in list(ranked)[:k]:
        pred = prediction_to_interval(item, default_half_width=default_half_width)
        if pred is None:
            continue
        for idx, gt in enumerate(gt_intervals):
            if temporal_iou(pred, gt) >= iou_threshold:
                matched_gt.add(idx)
    return len(matched_gt) / float(len(gt_intervals))


def temporal_hit_at_1(
    ranked: Sequence[Any],
    gt_intervals: Sequence[TemporalInterval],
    iou_threshold: float,
    *,
    default_half_width: float = DEFAULT_CLIP_HALF_WIDTH,
) -> float:
    """1.0 if the rank-1 prediction has ``tIoU >= iou_threshold`` with any GT segment, else 0.0."""
    if not ranked or not gt_intervals:
        return 0.0
    pred = prediction_to_interval(ranked[0], default_half_width=default_half_width)
    if pred is None:
        return 0.0
    return 1.0 if best_temporal_iou(pred, gt_intervals) >= iou_threshold else 0.0


def temporal_precision_at_k(
    ranked: Sequence[Any],
    k: int,
    gt_intervals: Sequence[TemporalInterval],
    iou_threshold: float,
    *,
    default_half_width: float = DEFAULT_CLIP_HALF_WIDTH,
) -> float:
    """Fraction of top-K predictions matching at least one GT segment at ``iou_threshold``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not gt_intervals:
        return 0.0
    hits = 0
    for item in list(ranked)[:k]:
        pred = prediction_to_interval(item, default_half_width=default_half_width)
        if pred is not None and best_temporal_iou(pred, gt_intervals) >= iou_threshold:
            hits += 1
    return hits / float(k)


def mean_top1_iou(
    ranked: Sequence[Any],
    gt_intervals: Sequence[TemporalInterval],
    *,
    default_half_width: float = DEFAULT_CLIP_HALF_WIDTH,
) -> float:
    """Best tIoU achieved by the rank-1 prediction (0.0 if empty)."""
    if not ranked or not gt_intervals:
        return 0.0
    pred = prediction_to_interval(ranked[0], default_half_width=default_half_width)
    if pred is None:
        return 0.0
    return best_temporal_iou(pred, gt_intervals)


def evaluate_temporal_run(
    runs: Sequence[Mapping[str, Any]],
    *,
    iou_thresholds: Iterable[float] = DEFAULT_IOU_THRESHOLDS,
    default_half_width: float = DEFAULT_CLIP_HALF_WIDTH,
    merge_gap_seconds: float = 3.5,
) -> Dict[str, float]:
    """Evaluate temporal localization across a list of query runs.

    Each run dict accepts:
    - ``ranked``: list of retrieved dicts
    - ``gt_intervals`` (optional): explicit ``List[TemporalInterval]``
    - ``relevant_timestamps`` (fallback): converted via ``timestamps_to_intervals``
    - ``tolerance_seconds`` (optional): used as ``half_width_seconds`` when building GT intervals
    """
    runs = list(runs)
    if not runs:
        raise ValueError("evaluate_temporal_run() requires at least one query run.")

    thresholds = [float(t) for t in iou_thresholds]
    top1_ious: List[float] = []
    out: Dict[str, float] = {}

    per_thresh_r1: Dict[float, List[float]] = {t: [] for t in thresholds}
    per_thresh_r5: Dict[float, List[float]] = {t: [] for t in thresholds}
    per_thresh_p5: Dict[float, List[float]] = {t: [] for t in thresholds}

    for run in runs:
        ranked = run.get("ranked", [])
        gt_intervals = run.get("gt_intervals")
        if gt_intervals is None:
            ts = run.get("relevant_timestamps", []) or []
            tol = float(run.get("tolerance_seconds", 1.0))
            gt_intervals = timestamps_to_intervals(
                ts,
                merge_gap_seconds=merge_gap_seconds,
                half_width_seconds=min(tol, 1.5),
            )
        top1_ious.append(
            mean_top1_iou(ranked, gt_intervals, default_half_width=default_half_width)
        )
        for t in thresholds:
            per_thresh_r1[t].append(
                temporal_hit_at_1(
                    ranked, gt_intervals, t, default_half_width=default_half_width
                )
            )
            per_thresh_r5[t].append(
                temporal_recall_at_k(
                    ranked, 5, gt_intervals, t, default_half_width=default_half_width
                )
            )
            per_thresh_p5[t].append(
                temporal_precision_at_k(
                    ranked, 5, gt_intervals, t, default_half_width=default_half_width
                )
            )

    n = float(len(runs))
    out["mean_temporal_iou"] = sum(top1_ious) / n
    for t in thresholds:
        tag = f"{t:.1f}"
        out[f"temporal_recall@1_iou_{tag}"] = sum(per_thresh_r1[t]) / n
        out[f"temporal_recall@5_iou_{tag}"] = sum(per_thresh_r5[t]) / n
        out[f"temporal_precision@5_iou_{tag}"] = sum(per_thresh_p5[t]) / n
    return out

