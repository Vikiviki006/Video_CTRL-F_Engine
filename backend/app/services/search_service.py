import time
import uuid
from typing import List, Optional
from sqlalchemy.orm import Session
from sqlalchemy import text
from app.core.config import get_settings
from app.core.constants import FRAMES_MEDIA_PREFIX
from app.core.logging import setup_logging
from app.db.vector import cosine_distance_sql
from app.models.video import Video
from app.models.frame import VideoFrame
from app.schemas.search import SearchRequest, SearchResult, SearchResponse
from app.services.model_service import get_model_service
from app.services.clip_service import generate_clip

logger = setup_logging()
settings = get_settings()


def _temporal_group(results: List[dict], window: float) -> List[dict]:
    """
    Group nearby timestamps into meaningful segments, **per video**.

    Grouping across videos was a bug: two unrelated videos with hits 2 seconds
    apart collapsed into one result, silently hiding a video. The de-duplication
    window therefore applies only inside one video's timeline.
    """
    if not results:
        return []

    by_video: dict = {}
    for result in results:
        by_video.setdefault(str(result["video_id"]), []).append(result)

    final: List[dict] = []
    group_id = 0
    for video_results in by_video.values():
        by_time = sorted(video_results, key=lambda r: r["timestamp_seconds"])
        current: List[dict] = [by_time[0]]
        groups: List[List[dict]] = []

        for r in by_time[1:]:
            if r["timestamp_seconds"] - current[-1]["timestamp_seconds"] <= window:
                current.append(r)
            else:
                groups.append(current)
                current = [r]
        groups.append(current)

        for group in groups:
            best = max(group, key=lambda x: x["score"])
            best["group_id"] = group_id
            group_id += 1
            final.append(best)

    # Re-sort by original score
    final.sort(key=lambda x: x["score"], reverse=True)
    return final


def _thumbnail_basename(thumbnail_path: str) -> str:
    """Return just the filename from a stored thumbnail path.

    ``video_frames.thumbnail_path`` is written with ``os.path.join``, so on
    Windows it contains backslashes (``data\\frames\\<video>\\00000000.jpg``).
    Splitting on ``/`` alone therefore returns the *entire* path, which produced
    malformed URLs like
    ``/media/frames/<video>/data\\frames\\<video>\\00000000.jpg`` and broke every
    thumbnail in the UI on Windows. Rows written on Linux still contain ``/``, so
    both separators are handled explicitly rather than assuming one platform.
    """
    return thumbnail_path.replace("\\", "/").rsplit("/", 1)[-1]


def search(db: Session, request: SearchRequest) -> SearchResponse:
    start = time.perf_counter()
    logger.info(f"Search query received: '{request.query}' | top_k={request.top_k}")

    model = get_model_service()
    query_emb = model.encode_text(request.query)[0].tolist()

    # The vector type, cast and the `<=>` operator are all qualified with the
    # schema PostgreSQL reports for the extension (Supabase: "extensions",
    # common local installs: "public"). Hard-coding either one breaks the other,
    # and a non-default schema is not on every role's search_path.
    distance = cosine_distance_sql("f.embedding", "emb")

    # Build SQL with optional video filter
    # Cosine distance: <=>   similarity = 1 - distance
    params = {
        "emb": str(query_emb),
        "limit": request.top_k * 3,  # over-fetch for grouping
        "min_score": request.min_score,
    }

    # NOTE ON THE CAST SYNTAX
    # -----------------------
    # This must be `CAST(:emb AS <schema>.vector)`, not `:emb::vector`.
    #
    # SQLAlchemy's `text()` bind-parameter regex is `(?<![:\w$]):(\w+)(?!:)` -
    # the trailing `(?!:)` lookahead exists precisely so PostgreSQL's `::` cast
    # operator is not mistaken for a bind parameter. The consequence is that in
    # `:emb::vector` the `:emb` group is rejected (it is followed by `:`) and is
    # never bound, so the raw text `:emb` is sent to the server and PostgreSQL
    # fails with `syntax error at or near ":"`.
    #
    # `CAST(:emb AS ...)` is exactly equivalent to `:emb::vector` in
    # PostgreSQL and binds correctly, because `:emb` there is followed by `)`.
    sql = f"""
        SELECT
            f.id AS frame_id,
            f.video_id,
            v.original_filename AS video_name,
            f.timestamp_seconds,
            f.thumbnail_path,
            1 - ({distance}) AS score
        FROM video_frames f
        JOIN videos v ON v.id = f.video_id
        WHERE v.status = 'ready'
          AND 1 - ({distance}) >= :min_score
    """
    if request.video_id:
        sql += " AND f.video_id = :video_id"
        params["video_id"] = str(request.video_id)

    sql += f" ORDER BY {distance} ASC LIMIT :limit"

    rows = db.execute(text(sql), params).mappings().all()

    raw_results = []
    for row in rows:
        thumb = row["thumbnail_path"]
        # Convert absolute path to URL path
        # Assuming FRAME_ROOT is mounted and served under /media/frames
        thumb_url = f"{FRAMES_MEDIA_PREFIX}/{row['video_id']}/{_thumbnail_basename(thumb)}"
        raw_results.append({
            "frame_id": row["frame_id"],
            "video_id": row["video_id"],
            "video_name": row["video_name"],
            "timestamp_seconds": float(row["timestamp_seconds"]),
            "score": float(row["score"]),
            "thumbnail_url": thumb_url,
            "clip_url": None,
            "group_id": None,
        })

    # Temporal grouping
    grouped = _temporal_group(raw_results, settings.TEMPORAL_GROUP_WINDOW)
    final = grouped[: request.top_k]

    latency = (time.perf_counter() - start) * 1000
    logger.info(f"Search completed | results={len(final)} | latency_ms={latency:.1f}")

    return SearchResponse(
        query=request.query,
        results=[SearchResult(**r) for r in final],
        total=len(final),
        latency_ms=round(latency, 2),
    )


def generate_result_clip(db: Session, frame_id: uuid.UUID) -> str:
    """Generate (or return existing) clip for a search result frame."""
    frame = db.query(VideoFrame).filter(VideoFrame.id == frame_id).first()
    if not frame:
        raise ValueError("Frame not found")
    video = db.query(Video).filter(Video.id == frame.video_id).first()
    if not video:
        raise ValueError("Video not found")

    clip_name = generate_clip(
        video_path=video.path,
        timestamp_seconds=frame.timestamp_seconds,
        duration=5.0,
        video_id=str(video.id),
    )
    return f"/media/clips/{clip_name}"
