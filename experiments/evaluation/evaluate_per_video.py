"""Per-video retrieval evaluation over the seven-video corpus.

The existing ``evaluate_retrieval`` CLI reports one corpus-level row per
condition. This module keeps the same metric definitions and the same live
pipeline, but **groups the queries by video** so each of the seven test videos
gets its own Recall@K / Precision@K / NDCG@K / MRR / MAP row.

It writes:

``per_video_metrics.csv``
    One row per (video, condition), with every metric at K = 1, 5, 10, 20.
``retrieval_metrics_7videos.csv``
    The corpus-level rows for the same run (condition A vs. condition D).
``per_video_summary.md``
    A generated Markdown rendering of the same records.
``predictions_7videos.json``
    The exact ranked lists that were scored, so the numbers are reproducible
    without re-running the model.

No metric value is typed by hand: every cell comes from
``experiments.evaluation.metrics.evaluate_run`` applied to results returned by
the production ``graph_search`` service.

Usage::

    python -m experiments.evaluation.evaluate_per_video \
        --dataset experiments/datasets/evaluation_7videos.csv \
        --top-k 20 --graph-depth 2 --ablation \
        --output experiments/results/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BACKEND = _REPO_ROOT / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from experiments.evaluation import reporting  # noqa: E402
from experiments.evaluation.dataset import (  # noqa: E402
    Dataset,
    DatasetError,
    Query,
    load_dataset,
    validate_dataset,
)
from experiments.evaluation.metrics import evaluate_run, latency_stats  # noqa: E402
from experiments.evaluation.ranking import ablation_configs  # noqa: E402

CONDITION_DESCRIPTIONS = {
    "A": "vector only (baseline)",
    "B": "vector + temporal",
    "C": "vector + graph",
    "D": "vector + graph + temporal (production)",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.evaluation.evaluate_per_video",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default="experiments/datasets/evaluation_7videos.csv",
        help="Annotated evaluation CSV covering the seven videos.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Results per query.")
    parser.add_argument(
        "--graph-depth", type=int, default=2, help="Graph expansion depth for C/D."
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run A/B/C/D. Without it, only A (baseline) and D (graph) run.",
    )
    parser.add_argument("--output", default="experiments/results/")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the dataset and exit; touches no database or model.",
    )
    return parser


def _ranked_rows(response: Any) -> List[Dict[str, Any]]:
    return [
        {
            "frame_id": str(r.frame_id),
            "timestamp_seconds": r.timestamp_seconds,
            "score": r.final_score,
        }
        for r in response.results
    ]


def run_live(
    db: Any,
    dataset: Dataset,
    *,
    top_k: int,
    graph_depth: int,
    condition: str,
    config: Any,
) -> Dict[str, Dict[str, Any]]:
    """Run one condition and return ``{query_id: {ranked, latency_ms, ...}}``."""
    from app.schemas.graph import GraphSearchRequest
    from app.services.graph_search_service import graph_search

    use_graph = condition in ("C", "D")
    depth = graph_depth if use_graph else 0
    out: Dict[str, Dict[str, Any]] = OrderedDict()

    for query in dataset.queries:
        request = GraphSearchRequest(
            query=query.query,
            video_id=query.video_id,
            top_k=top_k,
            graph_depth=depth,
            min_score=0.0,
        )
        t0 = time.perf_counter()
        response = graph_search(db, request, config=config)
        elapsed = (time.perf_counter() - t0) * 1000.0
        out[query.id] = {
            "ranked": _ranked_rows(response),
            "latency_ms": elapsed,
            "stage_latency_ms": dict(response.stage_latency_ms),
            "candidate_pool_size": response.candidate_pool_size,
            "graph_expanded_nodes": response.graph_expanded_nodes,
            "graph_traversed_edges": response.graph_traversed_edges,
        }
    return out


def _video_lookup(db: Any) -> Dict[str, str]:
    """Map ``str(video_id) -> original_filename`` for readable labels."""
    from app.models.video import Video

    return {
        str(v.id): v.original_filename
        for v in db.query(Video).all()
    }


def _metric_cells(result: Dict[str, Any]) -> Dict[str, Any]:
    """Pick the metric columns that should appear in the CSV."""
    keys = [
        "precision@1", "recall@1", "ndcg@1",
        "precision@5", "recall@5", "ndcg@5",
        "precision@10", "recall@10", "ndcg@10",
        "precision@20", "recall@20", "ndcg@20",
        "hitrate@1", "hitrate@5", "hitrate@10",
        "mrr", "map", "num_relevant_items",
    ]
    return {key: result.get(key) for key in keys}


def evaluate_condition(
    dataset: Dataset,
    per_query: Dict[str, Dict[str, Any]],
    condition: str,
    *,
    video_names: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Score every video separately, plus one ALL-VIDEOS row."""
    grouped: "OrderedDict[str, List[Query]]" = OrderedDict()
    for query in dataset.scorable:
        key = str(query.video_id) if query.video_id else "unscoped"
        grouped.setdefault(key, []).append(query)

    rows: List[Dict[str, Any]] = []
    for video_key, queries in grouped.items():
        runs = []
        latencies = []
        for query in queries:
            record = per_query.get(query.id, {})
            runs.append(query.to_run(record.get("ranked", [])))
            latencies.append(float(record.get("latency_ms", 0.0)))
        result = evaluate_run(runs)
        stats = latency_stats(latencies)
        rows.append(
            {
                "video_id": video_key,
                "video": video_names.get(video_key, video_key),
                "condition": condition,
                "description": CONDITION_DESCRIPTIONS.get(condition, condition),
                "metrics_status": "measured",
                "num_queries": len(queries),
                **_metric_cells(result),
                "latency_avg_ms": stats["avg_ms"],
                "latency_median_ms": stats["median_ms"],
                "latency_p95_ms": stats["p95_ms"],
            }
        )

    # Corpus row: all scorable queries in one run.
    runs = [q.to_run(per_query.get(q.id, {}).get("ranked", [])) for q in dataset.scorable]
    latencies = [float(per_query.get(q.id, {}).get("latency_ms", 0.0)) for q in dataset.scorable]
    result = evaluate_run(runs)
    stats = latency_stats(latencies)
    rows.append(
        {
            "video_id": "ALL",
            "video": "ALL VIDEOS",
            "condition": condition,
            "description": CONDITION_DESCRIPTIONS.get(condition, condition),
            "metrics_status": "measured",
            "num_queries": len(dataset.scorable),
            **_metric_cells(result),
            "latency_avg_ms": stats["avg_ms"],
            "latency_median_ms": stats["median_ms"],
            "latency_p95_ms": stats["p95_ms"],
        }
    )
    return rows


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    reporting.write_csv(path, rows)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_markdown(
    rows: Sequence[Dict[str, Any]], *, dataset_path: str, top_k: int, depth: int
) -> str:
    """Render the per-video tables from the same row objects as the CSV."""
    lines = [
        "# Per-video evaluation — seven-video corpus",
        "",
        f"_Generated by `experiments.evaluation.evaluate_per_video` from "
        f"`{dataset_path}`. Top-K = {top_k}, graph depth = {depth}._",
        "",
        "Every number is computed by `experiments.evaluation.metrics.evaluate_run` "
        "from the ranked lists the production pipeline returned. `N/A` means the "
        "measurement does not exist; it is never used for zero.",
        "",
    ]

    def table(header: Sequence[str], body: Sequence[Sequence[Any]]) -> None:
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join("---" for _ in header) + " |")
        for row in body:
            lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
        lines.append("")

    production = [r for r in rows if str(r.get("condition")) == "D"]
    if production:
        lines.append("## Recall@K by video — condition D (production)")
        lines.append("")
        table(
            ["video", "queries", "recall@1", "recall@5", "recall@10", "recall@20"],
            [
                [
                    r.get("video"),
                    r.get("num_queries"),
                    r.get("recall@1"),
                    r.get("recall@5"),
                    r.get("recall@10"),
                    r.get("recall@20"),
                ]
                for r in production
            ],
        )

        lines.append("## All metrics by video — condition D (production)")
        lines.append("")
        table(
            [
                "video", "queries",
                "recall@10", "precision@10", "ndcg@10",
                "hitrate@10", "mrr", "map", "relevant_items",
            ],
            [
                [
                    r.get("video"),
                    r.get("num_queries"),
                    r.get("recall@10"),
                    r.get("precision@10"),
                    r.get("ndcg@10"),
                    r.get("hitrate@10"),
                    r.get("mrr"),
                    r.get("map"),
                    r.get("num_relevant_items"),
                ]
                for r in production
            ],
        )

    baseline = {str(r.get("video_id")): r for r in rows if str(r.get("condition")) == "A"}
    graph = {str(r.get("video_id")): r for r in rows if str(r.get("condition")) == "D"}
    comparison_keys = [k for k in graph if k != "ALL"]
    if comparison_keys:
        lines.append("## Vector-only (A) vs. graph (D), Recall@10")
        lines.append("")
        body = []
        for key in comparison_keys:
            a = baseline.get(key, {}).get("recall@10")
            d = graph.get(key, {}).get("recall@10")
            delta = (
                float(d) - float(a)
                if a is not None and d is not None
                else None
            )
            body.append([graph[key].get("video"), a, d, delta])
        table(["video", "A recall@10", "D recall@10", "delta (D-A)"], body)

    corpus = [r for r in rows if str(r.get("video_id")) == "ALL"]
    if corpus:
        lines.append("## Corpus-level rows by condition")
        lines.append("")
        table(
            [
                "condition", "queries",
                "recall@1", "recall@5", "recall@10", "recall@20",
                "precision@10", "ndcg@10", "hitrate@10", "mrr", "map",
            ],
            [
                [
                    r.get("condition"),
                    r.get("num_queries"),
                    r.get("recall@1"),
                    r.get("recall@5"),
                    r.get("recall@10"),
                    r.get("recall@20"),
                    r.get("precision@10"),
                    r.get("ndcg@10"),
                    r.get("hitrate@10"),
                    r.get("mrr"),
                    r.get("map"),
                ]
                for r in corpus
            ],
        )

    lines.append(
        "The `ALL VIDEOS` row is the corpus-level mean over every annotated query, "
        "weighted equally per query (not per video)."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    validation = validate_dataset(dataset)
    print("Dataset")
    for key, value in validation.items():
        if key in ("scorable_query_ids", "unscorable_query_ids"):
            print(f"  {key}: {len(value)}")
        elif key == "warnings":
            for warning in value:
                print(f"  WARNING: {warning}")
        else:
            print(f"  {key}: {value}")

    if args.dry_run:
        print("\n--dry-run: dataset validated, nothing was executed.")
        return 0

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    from app.db.session import SessionLocal

    db = SessionLocal()
    try:
        # Warm the model and the text tower before any timed query. Without
        # this, the first query of the first condition absorbs the ~1.5 min
        # checkpoint load and its latency is not comparable with the rest.
        from app.services.model_service import get_model_service

        get_model_service().encode_text("warmup")

        video_names = _video_lookup(db)
        conditions = ["A", "B", "C", "D"] if args.ablation else ["A", "D"]
        all_rows: List[Dict[str, Any]] = []
        predictions: Dict[str, Any] = {
            "dataset": str(args.dataset),
            "top_k": args.top_k,
            "graph_depth": args.graph_depth,
            "conditions": {},
        }

        for condition in conditions:
            print(f"\nRunning condition {condition} ...")
            per_query = run_live(
                db,
                dataset,
                top_k=args.top_k,
                graph_depth=args.graph_depth,
                condition=condition,
                config=ablation_configs()[condition],
            )
            rows = evaluate_condition(
                dataset, per_query, condition, video_names=video_names
            )
            all_rows.extend(rows)
            predictions["conditions"][condition] = {
                qid: {"ranked": rec["ranked"], "latency_ms": rec["latency_ms"]}
                for qid, rec in per_query.items()
            }
            for row in rows:
                print(
                    f"  {row['video'][:34]:34s} "
                    f"R@10={_fmt(row.get('recall@10'))} "
                    f"P@10={_fmt(row.get('precision@10'))} "
                    f"NDCG@10={_fmt(row.get('ndcg@10'))} "
                    f"MRR={_fmt(row.get('mrr'))} MAP={_fmt(row.get('map'))}"
                )

        per_video_path = output_dir / "per_video_metrics.csv"
        _write_csv(per_video_path, all_rows)

        corpus_rows = [r for r in all_rows if r["video_id"] == "ALL"]
        corpus_path = output_dir / "retrieval_metrics_7videos.csv"
        _write_csv(corpus_path, corpus_rows)

        predictions_path = output_dir / "predictions_7videos.json"
        predictions_path.write_text(
            json.dumps(predictions, indent=2), encoding="utf-8"
        )

        summary_path = output_dir / "per_video_summary.md"
        summary_path.write_text(
            build_markdown(
                all_rows,
                dataset_path=str(args.dataset),
                top_k=args.top_k,
                depth=args.graph_depth,
            ),
            encoding="utf-8",
        )

        print("\nWrote:")
        for path in (per_video_path, corpus_path, predictions_path, summary_path):
            print(f"  {path}")
    finally:
        db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
