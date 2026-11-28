"""Index every video in a directory through the real production pipeline.

This is a thin, reproducible wrapper around
``app.services.video_service.process_video_background`` so the seven test
videos can be indexed without running the FastAPI server. It performs exactly
the same work as an upload: copy the file into ``MEDIA_ROOT``, create the
``videos`` row, then run adaptive keyframe extraction -> SigLIP-2 embeddings ->
relational graph construction.

Videos already indexed (same ``original_filename`` and ``status='ready'``) are
skipped, so the script is idempotent.

Usage::

    python -m experiments.evaluation.index_corpus \
        --video-dir experiments/datasets/videos
"""

from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BACKEND = _REPO_ROOT / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.evaluation.index_corpus",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--video-dir",
        default="experiments/datasets/videos",
        help="Directory holding the source videos.",
    )
    parser.add_argument(
        "--pattern",
        default="*.mp4",
        help="Glob used to select videos (default: *.mp4).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index a video even when a ready row already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from app.core.config import get_settings
    from app.db.session import SessionLocal
    from app.models.video import Video
    from app.services.video_service import get_video_metadata, process_video_background

    settings = get_settings()
    video_dir = Path(args.video_dir)
    if not video_dir.is_absolute():
        video_dir = _REPO_ROOT / video_dir
    sources = sorted(video_dir.glob(args.pattern))
    if not sources:
        print(f"ERROR: no videos matched {args.pattern} in {video_dir}", file=sys.stderr)
        return 2

    media_root = settings.media_root_path
    media_root.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    try:
        for source in sources:
            existing = (
                db.query(Video)
                .filter(
                    Video.original_filename == source.name,
                    Video.status == "ready",
                )
                .order_by(Video.created_at.desc())
                .first()
            )
            if existing is not None and not args.force:
                print(
                    f"SKIP  {source.name} -> already indexed "
                    f"(video_id={existing.id}, status=ready)"
                )
                continue

            video_id = uuid.uuid4()
            target = media_root / f"{video_id}{source.suffix.lower()}"
            shutil.copy2(source, target)

            try:
                meta = get_video_metadata(str(target))
            except Exception as exc:  # noqa: BLE001 - surface the real reason
                target.unlink(missing_ok=True)
                print(f"ERROR {source.name}: {exc}", file=sys.stderr)
                continue

            video = Video(
                id=video_id,
                filename=target.name,
                original_filename=source.name,
                path=str(target),
                duration_seconds=meta["duration_seconds"],
                fps=meta["fps"],
                frame_count=meta["frame_count"],
                status="queued",
            )
            db.add(video)
            db.commit()

            print(
                f"INDEX {source.name} | video_id={video_id} | "
                f"duration={meta['duration_seconds']:.1f}s | frames={meta['frame_count']}"
            )
            process_video_background(video_id)

            db.expire_all()
            refreshed = db.query(Video).filter(Video.id == video_id).first()
            if refreshed is None:
                print(f"ERROR {source.name}: row disappeared", file=sys.stderr)
            elif refreshed.status != "ready":
                print(
                    f"ERROR {source.name}: status={refreshed.status} "
                    f"reason={refreshed.error_message}",
                    file=sys.stderr,
                )
            else:
                from sqlalchemy import func, select

                from app.models.frame import VideoFrame

                retained = (
                    db.execute(
                        select(func.count())
                        .select_from(VideoFrame)
                        .where(VideoFrame.video_id == video_id)
                    ).scalar()
                    or 0
                )
                print(f"  ready | retained_frames={retained}")
    finally:
        db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
