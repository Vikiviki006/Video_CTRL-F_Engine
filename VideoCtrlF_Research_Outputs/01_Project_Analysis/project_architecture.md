# VideoCtrl-F: Existing Project Architecture

## 1. Overview
VideoCtrl-F is a semantic video retrieval and temporal localization framework built on FastAPI, PostgreSQL + pgvector, SigLIP-2, and Streamlit. It indexes uploaded videos by extracting adaptive keyframes, computing 1152-dimensional L2-normalized image embeddings with SigLIP-2, storing vectors in pgvector with HNSW indexing, and constructing a per-video relational graph connecting videos, scenes, and frames.

## 2. Repository Structure
| Directory / File | Role |
|---|---|
| `backend/app/main.py` | FastAPI application factory, CORS middleware, static media mounts, `/health` |
| `backend/app/core/config.py` | Pydantic `Settings` class; resolves `.env` from repository root |
| `backend/app/core/constants.py` | Shared API route prefixes, media URL prefixes, graph vocabulary |
| `backend/app/db/session.py` | SQLAlchemy engine & session factory |
| `backend/app/db/vector.py` | Dynamic schema-qualified `vector` / `<=>` cosine distance SQL helper |
| `backend/app/db/init.sql` | Base PostgreSQL DDL (`videos`, `video_frames`, HNSW index) |
| `backend/alembic/versions/0001_graph_layer.py` | Migration adding `graph_nodes` and `graph_edges` tables |
| `backend/app/models/` | SQLAlchemy ORM models (`Video`, `VideoFrame`, `GraphNode`, `GraphEdge`) |
| `backend/app/services/` | Core business logic (extraction, embedding, search, graph build/traverse/rank) |
| `backend/app/api/v1/routers/` | REST endpoints (`/videos`, `/search`, `/search/graph`, `/videos/{id}/graph`) |
| `backend/tests/` | Unit and integration test suite (195 tests collected) |
| `streamlit_app/` | Streamlit web UI (Search, Upload/Library, Graph Explorer, About) |
| `experiments/evaluation/` | Evaluation harness, dataset loaders, IR & temporal metrics, reporting |
| `experiments/datasets/` | 7-video evaluation corpus (`videos/`), annotations JSON, CSV datasets |
| `experiments/visualization/` | Matplotlib figure generation scripts |
| `config/` | Shared settings facade for Streamlit and experiment scripts |
| `supabase/` | Supabase DDL (`setup.sql`) and verification script (`setup.py`) |

## 3. End-to-End Pipelines
1. **Indexing Pipeline (`video_service.py` -> `embedding_service.py` -> `graph_service.py`)**:
   - Video is decoded frame-by-frame via OpenCV (`cv2.VideoCapture`).
   - Adaptive keyframe extraction selects frames based on normalized grayscale MAD vs. previous kept frame (`FRAME_DIFF_THRESHOLD = 0.08`) and temporal bounds (`MIN_FRAME_INTERVAL_SECONDS = 0.5`, `MAX_FRAME_INTERVAL_SECONDS = 3.0`).
   - Retained frames are saved as 320x180 JPEG thumbnails and batch-encoded (`BATCH_SIZE = 8`) using `google/siglip2-so400m-patch14-384` (1152-d).
   - Frames and embeddings are inserted into `video_frames`.
   - Relational graph (`VIDEO` -> `SCENE` -> `FRAME`, `FOLLOWED_BY`/`PRECEDES`, `SIMILAR_TO`) is built in the same transaction.
2. **Vector-Only Baseline Search (`search_service.py`)**:
   - Query text is encoded with SigLIP-2 text tower (`padding="max_length"`, `max_length=64`).
   - pgvector `<=>` cosine distance retrieves top `3 * top_k` frames above `min_score`.
   - `_temporal_group()` groups hits per video within `TEMPORAL_GROUP_WINDOW = 3.0s` and keeps the highest-scoring frame per group.
3. **Graph-Aware Search (`graph_search_service.py`)**:
   - Fetches `top_k * GRAPH_CANDIDATE_MULTIPLIER` (default `3`) seed frames via the same pgvector SQL query.
   - `expand_from_seeds()` runs bounded BFS (`GRAPH_MAX_DEPTH = 2`, `GRAPH_MAX_NODES = 200`).
   - `rank_candidates()` computes `FinalScore` from `VectorScore`, `GraphScore`, `TemporalScore`, and `ConfidenceScore`.
