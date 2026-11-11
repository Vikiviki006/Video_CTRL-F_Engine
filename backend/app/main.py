from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.v1.router import api_router
from app.core.config import get_settings, redact_database_url
from app.core.constants import (
    APP_DESCRIPTION,
    APP_NAME,
    APP_VERSION,
    CLIPS_MEDIA_PREFIX,
    FRAMES_MEDIA_PREFIX,
    VIDEOS_MEDIA_PREFIX,
)
from app.core.logging import setup_logging

settings = get_settings()
logger = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("VideoCtrl-F backend started")
    try:
        logger.info("\n" + settings.format_database_report())
    except RuntimeError as exc:
        logger.error(f"Database is not configured: {redact_database_url(exc)}")
    else:
        # A restart kills FastAPI BackgroundTasks. Anything still marked
        # queued/processing has no worker anymore and must not stay stuck.
        try:
            from app.services.video_service import reconcile_stuck_videos

            reconcile_stuck_videos()
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(f"Startup reconciliation skipped: {redact_database_url(exc)}")
    yield
    logger.info("VideoCtrl-F backend stopped")


app = FastAPI(
    title=APP_NAME,
    description=APP_DESCRIPTION,
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure media directories exist. Paths are resolved from the repository in
# app.core.config, so this is identical regardless of the working directory.
for directory in (
    settings.media_root_path,
    settings.frame_root_path,
    settings.clip_root_path,
):
    directory.mkdir(parents=True, exist_ok=True)

# Mount static media (thumbnails + clips)
# Frames are under FRAME_ROOT/<video_id>/<frame>.jpg
app.mount(FRAMES_MEDIA_PREFIX, StaticFiles(directory=str(settings.frame_root_path)), name="frames")
app.mount(CLIPS_MEDIA_PREFIX, StaticFiles(directory=str(settings.clip_root_path)), name="clips")
app.mount(VIDEOS_MEDIA_PREFIX, StaticFiles(directory=str(settings.media_root_path)), name="videos")

app.include_router(api_router)


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok"}


@app.get("/health/db", tags=["Health"])
def health_db():
    """``SELECT 1`` plus a secret-free provider/host report."""
    from app.db.session import database_health

    try:
        report = database_health()
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "detail": redact_database_url(exc),
            },
        )
    return {"status": "ok", "database": report}


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception(f"Unhandled error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
