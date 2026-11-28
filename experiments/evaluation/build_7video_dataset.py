"""Build the seven-video evaluation CSV from human annotations.

The annotation source (``evaluation_7videos.annotations.json``) is keyed by
**filename**, because a UUID changes every time a video is re-indexed. This
script resolves each filename to the currently indexed ``videos.id`` and writes
``evaluation_7videos.csv`` in the format ``dataset.load_dataset`` expects.

It refuses to write a partial dataset: if any annotated video is missing from
the database, it lists the missing filenames and exits non-zero. A silently
missing video would make the corpus look smaller than it is.

Usage::

    python -m experiments.evaluation.build_7video_dataset \
        --annotations experiments/datasets/evaluation_7videos.annotations.json \
        --output experiments/datasets/evaluation_7videos.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BACKEND = _REPO_ROOT / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.evaluation.build_7video_dataset",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--annotations",
        default="experiments/datasets/evaluation_7videos.annotations.json",
    )
    parser.add_argument(
        "--output",
        default="experiments/datasets/evaluation_7videos.csv",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from app.db.session import SessionLocal
    from app.models.video import Video

    annotations_path = Path(args.annotations)
    if not annotations_path.is_absolute():
        annotations_path = _REPO_ROOT / annotations_path
    spec = json.loads(annotations_path.read_text(encoding="utf-8"))

    db = SessionLocal()
    try:
        videos = db.query(Video).filter(Video.status == "ready").all()
        by_name = {v.original_filename: v for v in videos}
    finally:
        db.close()

    missing = [name for name in spec["videos"] if name not in by_name]
    if missing:
        print(
            "ERROR: these annotated videos are not indexed (status='ready'):\n  "
            + "\n  ".join(missing)
            + "\nRun: python -m experiments.evaluation.index_corpus",
            file=sys.stderr,
        )
        return 2

    rows = []
    for filename, queries in spec["videos"].items():
        video = by_name[filename]
        for query in queries:
            rows.append(
                {
                    "id": query["id"],
                    "query": query["query"],
                    "video_id": str(video.id),
                    "ground_truth_timestamps": "|".join(
                        f"{float(t):g}" for t in query["timestamps"]
                    ),
                    "tolerance_seconds": query.get("tolerance_seconds", 2.0),
                    "notes": query.get("notes", ""),
                }
            )

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = _REPO_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "query",
        "video_id",
        "ground_truth_timestamps",
        "tolerance_seconds",
        "notes",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {len(rows)} annotated queries -> {output_path}")
    for filename in spec["videos"]:
        video = by_name[filename]
        count = len(spec["videos"][filename])
        print(f"  {filename:34s} video_id={video.id}  queries={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
