"""Unit tests for temporal localization metrics and experiment config."""

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.evaluation.experiment_config import ExperimentConfig  # noqa: E402
from experiments.evaluation.temporal_metrics import (  # noqa: E402
    TemporalInterval,
    best_temporal_iou,
    evaluate_temporal_run,
    mean_top1_iou,
    prediction_to_interval,
    temporal_hit_at_1,
    temporal_iou,
    temporal_precision_at_k,
    temporal_recall_at_k,
    timestamps_to_intervals,
)


def test_temporal_iou_exact_overlap():
    a = TemporalInterval(10.0, 15.0)
    b = TemporalInterval(10.0, 15.0)
    assert temporal_iou(a, b) == pytest.approx(1.0)


def test_temporal_iou_partial_overlap():
    # P=[10, 15] (len 5), G=[12, 18] (len 6), intersection=[12, 15] (len 3), union=8 -> 3/8=0.375
    p = TemporalInterval(10.0, 15.0)
    g = TemporalInterval(12.0, 18.0)
    assert temporal_iou(p, g) == pytest.approx(0.375)


def test_temporal_iou_disjoint():
    p = TemporalInterval(0.0, 5.0)
    g = TemporalInterval(6.0, 10.0)
    assert temporal_iou(p, g) == 0.0


def test_timestamps_to_intervals_merges_contiguous():
    ts = [0.0, 0.5, 1.0, 10.0, 11.0]
    intervals = timestamps_to_intervals(ts, merge_gap_seconds=3.5, half_width_seconds=1.0)
    assert intervals == [
        TemporalInterval(0.0, 2.0),
        TemporalInterval(9.0, 12.0),
    ]


def test_prediction_to_interval_uses_explicit_or_fallback():
    explicit = prediction_to_interval({"segment_start": 4.0, "segment_end": 9.0})
    assert explicit == TemporalInterval(4.0, 9.0)

    fallback = prediction_to_interval({"timestamp_seconds": 1.0}, default_half_width=2.5)
    assert fallback == TemporalInterval(0.0, 3.5)

    assert prediction_to_interval({}) is None


def test_temporal_hit_and_recall_at_thresholds():
    # GT: [10, 15] (len 5). Pred1: ts=12.5 -> [10, 15] -> IoU=1.0
    # Pred2: ts=16.0 -> [13.5, 18.5] (len 5) -> inter [13.5, 15]=1.5, union=8.5 -> IoU=3/17 ~ 0.176
    gt = [TemporalInterval(10.0, 15.0)]
    ranked_hit = [{"timestamp_seconds": 12.5}]
    assert temporal_hit_at_1(ranked_hit, gt, 0.3) == 1.0
    assert temporal_hit_at_1(ranked_hit, gt, 0.5) == 1.0
    assert temporal_hit_at_1(ranked_hit, gt, 0.7) == 1.0

    ranked_miss = [{"timestamp_seconds": 16.0}, {"timestamp_seconds": 12.5}]
    assert temporal_hit_at_1(ranked_miss, gt, 0.3) == 0.0
    assert temporal_recall_at_k(ranked_miss, 2, gt, 0.7) == 1.0
    assert temporal_precision_at_k(ranked_miss, 2, gt, 0.5) == pytest.approx(0.5)


def test_evaluate_temporal_run_handles_empty_and_valid():
    with pytest.raises(ValueError):
        evaluate_temporal_run([])

    runs = [
        {
            "ranked": [{"timestamp_seconds": 12.5}],
            "gt_intervals": [TemporalInterval(10.0, 15.0)],
        },
        {
            "ranked": [{"timestamp_seconds": 50.0}],
            "gt_intervals": [TemporalInterval(10.0, 15.0)],
        },
    ]
    res = evaluate_temporal_run(runs)
    assert res["mean_temporal_iou"] == pytest.approx(0.5)
    assert res["temporal_recall@1_iou_0.3"] == pytest.approx(0.5)
    assert res["temporal_recall@1_iou_0.5"] == pytest.approx(0.5)
    assert res["temporal_recall@1_iou_0.7"] == pytest.approx(0.5)


def test_experiment_config_save_and_id(tmp_path: Path):
    cfg = ExperimentConfig(
        experiment_name="baseline",
        dataset_path="experiments/datasets/evaluation_7videos.csv",
        graph_depth=0,
    )
    assert cfg.experiment_id.startswith("baseline_")
    saved = cfg.save_json(tmp_path / "cfg.json")
    loaded = json.loads(saved.read_text(encoding="utf-8"))
    assert loaded["graph_depth"] == 0
    assert loaded["model_checkpoint"] == "google/siglip2-so400m-patch14-384"

