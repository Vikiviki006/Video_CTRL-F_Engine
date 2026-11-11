import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

import cv2
from fastapi import BackgroundTasks, UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.constants import ALLOWED_VIDEO_EXTENSIONS
from app.core.logging import setup_logging
from app.models.video import Video
from app.services.embedding_service import extract_adaptive_keyframes, process_and_store_embeddings

logger = setup_logging()
settings = get_settings()

ALLOWED_EXTENSIONS = ALLOWED_VIDEO_EXTENSIONS

CHUNK_SIZE = 1024 * 1024


def _sanitize_filename(name: str) -> str:
    """Basic sanitization – keep only safe characters."""
    base = os.path.basename(name)
    safe = "".join(c for c in base if c.isalnum() or c in "._- ")
    return safe[:200] or "video"


def validate_upload(file: UploadFile) -> None:
    if not file.filename:
        raise ValueError("Empty filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported format. Allowed: "
            + ", ".join(sorted(ALLOWED_EXTENSIONS))
        )


def save_upload(file: UploadFile, video_id: uuid.UUID) -> str:
    """Save an upload under MEDIA_ROOT, enforcing the size cap while streaming.

    The previous implementation wrote the entire file first and checked its
    size afterwards, which let a too-large upload fill the disk before being
    rejected. The limit is now enforced per chunk.
    """
    media_root = settings.media_root_path
    media_root.mkdir(parents=True, exist_ok=True)

    ext = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    filename = f"{video_id}{ext}"
    path = media_root / filename
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    written = 0

    try:
        with open(path, "wb") as target:
            while True:
                chunk = file.file.read(CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_bytes:
                    raise ValueError(
                        f"File exceeds maximum upload size of "
                        f"{settings.MAX_UPLOAD_MB} MB"
                    )
                target.write(chunk)
    except Exception:
        path.unlink(missing_ok=True)
        raise

    if written < 1024:
        path.unlink(missing_ok=True)
        raise ValueError("Uploaded file is empty or too small")

    return str(path)


def get_video_metadata(path: str) -> dict:
    """Extract duration, fps, frame_count using OpenCV."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Invalid or unsupported video file")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if fps <= 0 or frame_count <= 0:
        raise ValueError("Video has no decodable frames or a zero frame rate")
    duration = frame_count / fps
    return {"duration_seconds": duration, "fps": fps, "frame_count": frame_count}


def process_video_background(video_id: uuid.UUID, db_url: str | None = None) -> None:
    """
    Background task: adaptive keyframe extraction → embedding → graph build → DB insert.
    Designed so it can later be moved to Celery/RQ without rewriting callers.

    Transaction policy
    ------------------
    ``status='processing'`` is committed first (so the UI can see it). Frames,
    thumbnails and graph rows are then written in **one** transaction: the
    embedding service flushes instead of committing, and this function commits
    only after the graph exists. Any failure rolls the whole unit of work back
    and marks the video ``failed``, so a half-indexed video cannot happen.

    Graph-layer integration (Phase 1)
    ---------------------------------
    The graph is built by ``graph_service.build_graph_for_video`` immediately
    after the frames are flushed and before ``status`` becomes ``ready``.
    Set ``GRAPH_ENABLED=false`` to index exactly as before, with no graph rows.
    """
    from app.db.session import SessionLocal

    try:
        db = SessionLocal()
    except Exception as exc:
        logger.debug(f"Background task could not open a session: {exc}")
        return
    try:
        video = db.query(Video).filter(Video.id == video_id).first()
        if not video:
            logger.error(f"Video {video_id} not found for processing")
            return

        video.status = "processing"
        video.error_message = None
        db.commit()
        logger.info(f"Processing started for video {video_id}")

        # Adaptive extraction
        retained = extract_adaptive_keyframes(video.path)

        if not retained:
            video.status = "failed"
            video.error_message = "No frames could be extracted"
            db.commit()
            return

        # Embed + store. Commits are deliberately deferred to this task.
        inserted = process_and_store_embeddings(db, video_id, video.path, retained)

        # Build the relational graph from the frames just persisted. Import is
        # local so that a graph-layer import failure cannot break frame-only
        # indexing, matching the Celery-deferral style already used above.
        graph_stats = None
        if settings.GRAPH_ENABLED:
            from app.services.graph_service import build_graph_for_video

            # No frame_images is passed: frame identity and embeddings are
            # reloaded from the database, which is the authoritative record
            # of what was actually indexed. A future real extractor will
            # need PIL images, which is precisely why that hook lives in
            # graph_service rather than here.
            graph_stats = build_graph_for_video(db, video_id, run_extractor=True)

        # Update metadata
        meta = get_video_metadata(video.path)
        video.duration_seconds = meta["duration_seconds"]
        video.fps = meta["fps"]
        video.frame_count = meta["frame_count"]
        video.status = "ready"
        video.error_message = None
        db.commit()
        logger.info(
            f"Processing completed for video {video_id} | frames_stored={inserted}"
            + (f" | graph={graph_stats.as_dict()}" if graph_stats else " | graph=disabled")
        )

    except Exception as e:
        logger.exception(f"Processing failed for video {video_id}: {e}")
        try:
            db.rollback()
            video = db.query(Video).filter(Video.id == video_id).first()
            if video:
                video.status = "failed"
                video.error_message = str(e)[:500]
                db.commit()
            # Thumbnails from the rolled-back run are unreferenced; remove them
            # so a retry starts clean. Media itself is kept for diagnosis.
            frame_dir = settings.frame_root_path / str(video_id)
            if frame_dir.is_dir():
                shutil.rmtree(frame_dir, ignore_errors=True)
        except Exception:
            logger.exception(f"Could not mark video {video_id} as failed")
    finally:
        db.close()


def reconcile_stuck_videos() -> int:
    """Mark rows interrupted by a process restart as failed.

    FastAPI ``BackgroundTasks`` live inside the server process. If uvicorn is
    stopped (or reloaded) mid-index, the row would otherwise stay ``processing``
    forever with no worker. Called once at startup, before serving requests.
    """
    from app.db.session import SessionLocal

    try:
        db = SessionLocal()
        stuck = (
            db.query(Video)
            .filter(Video.status.in_(("queued", "processing")))
            .all()
        )
        for video in stuck:
            video.status = "failed"
            video.error_message = (
                "Indexing was interrupted by a backend restart. "
                "Upload the video again to re-index it."
            )
        if stuck:
            db.commit()
            logger.warning(
                f"Marked {len(stuck)} interrupted video(s) as failed at startup"
            )
        return len(stuck)
    except Exception as exc:
        db.rollback()
        logger.warning(f"Could not reconcile interrupted videos: {exc}")
        return 0
    finally:
        db.close()


def create_video_record(
    db: Session,
    file: UploadFile,
    background_tasks: BackgroundTasks,
) -> Video:
    """Create DB record, save file, enqueue background processing."""
    validate_upload(file)
    video_id = uuid.uuid4()
    original = _sanitize_filename(file.filename or "video")

    path = save_upload(file, video_id)

    try:
        meta = get_video_metadata(path)
    except Exception as e:
        Path(path).unlink(missing_ok=True)
        raise ValueError(f"Invalid video: {e}")

    video = Video(
        id=video_id,
        filename=os.path.basename(path),
        original_filename=original,
        path=path,
        duration_seconds=meta["duration_seconds"],
        fps=meta["fps"],
        frame_count=meta["frame_count"],
        status="queued",
    )
    db.add(video)
    db.commit()
    db.refresh(video)

    logger.info(
        f"Upload completed | id={video_id} | original={original} | "
        f"size={os.path.getsize(path) / (1024 * 1024):.1f} MB"
    )

    # Enqueue background processing. The task creates its own session.
    background_tasks.add_task(process_video_background, video_id)

    return video


def list_videos(db: Session, skip: int = 0, limit: int = 50) -> list[Video]:
    return db.query(Video).order_by(Video.created_at.desc()).offset(skip).limit(limit).all()


def count_videos(db: Session) -> int:
    return int(db.query(Video).count())


def get_video(db: Session, video_id: uuid.UUID) -> Optional[Video]:
    return db.query(Video).filter(Video.id == video_id).first()
