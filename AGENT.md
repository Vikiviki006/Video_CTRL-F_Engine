# VideoCtrl-F — Agent Documentation

## Project overview

**VideoCtrl-F** is an adaptive keyframe and SigLIP-2 based semantic video
retrieval framework, extended with a relational knowledge-graph layer and
graph-aware re-ranking.

Upload a video → adaptive keyframes → SigLIP-2 embeddings (1152-d) → PostgreSQL
+ pgvector. A text query is embedded in the same space and the closest frames
are returned as timestamps and clips. Each video also gets a relational graph
(scenes, frames, measured similarity) that re-ranks results and explains them.

**Current stack:** FastAPI backend + Streamlit UI + PostgreSQL (local or
Supabase) with pgvector. **Docker has been removed.** The React frontend is
archived under `legacy/frontend-react/`.

---

## Current implementation status

### ✅ Complete & verified in code

| Component | Status | Verification |
|---|---|---|
| Backend API (FastAPI) | Complete | test suite |
| Adaptive keyframe extraction | Complete | unit tested |
| SigLIP-2 embeddings (image + text) | Complete | singleton + text-padding regression test |
| pgvector integration | Complete | HNSW, cosine |
| Relational graph layer | Complete | schema + construction + traversal |
| Bounded graph traversal | Complete | 43 tests, query-count assertions |
| Graph-aware re-ranking | Complete | 42 tests, ablation A/B/C/D |
| Evaluation metrics | Complete | 55 tests vs hand-computed values |
| Visualization (8 figures) | Complete | end-to-end tested |
| Streamlit UI | Complete | search, upload, graph explorer |
| Supabase setup | Complete | `setup.sql` + `setup.py --verify` |
| Central config | Complete | `backend/app/core/config.py` + `constants.py` + `config/` |
| Alembic migrations | Complete | additive, verified via `--sql` |

### 🔄 Partially complete / environment-dependent

| Component | State | Blocker |
|---|---|---|
| End-to-end indexing | code ready | needs a reachable pgvector database |
| Live retrieval evaluation | code ready | needs indexed video + annotations |
| Concept extraction layer | interface ready | no detector/OCR/ASR/captioner |
| Supabase Storage uploads | not wired | media still on local disk |

### ❌ Not yet measured (no data)

Latency per stage, frame reduction %, storage overhead and graph expansion
counts are implemented. They are reported as `N/A` until a live index and
ground-truth annotations exist.

---

## Architecture

### Three flows

1. **Upload/indexing** — Video → adaptive frames → SigLIP-2 embeddings →
   pgvector + relational graph (one background transaction).
2. **Search (baseline)** — Text query → SigLIP-2 text embedding → pgvector
   top-K → temporal grouping → results.
3. **Graph search** — Text query → pgvector candidates → bounded graph
   expansion → four-term re-ranking → results + evidence.

### Relational graph schema

```
VIDEO → CONTAINS → SCENE → CONTAINS → FRAME
FRAME → BELONGS_TO → SCENE
FRAME → FOLLOWED_BY / PRECEDES → FRAME      (timestamp ordering)
FRAME → SIMILAR_TO → FRAME                  (measured cosine ≥ 0.80)
FRAME → DEPICTS → CONCEPT/OBJECT/TEXT       (empty — no extractor)
```

Every edge records a `basis` in `metadata`. There is no fabricated edge.

### Scoring

```
FinalScore = (α·VectorScore + β·GraphScore + γ·TemporalScore + δ·ConfidenceScore)
             / (α+β+γ+δ)

GraphScore = (a_d·DirectSimilarity + a_s·SceneOverlap
             + a_c·EdgeConfidence + a_t·TemporalAdjacency) / (a_d+a_s+a_c+a_t)
```

Defaults: α=0.65, β=0.20, γ=0.10, δ=0.05 | a_d=0.40, a_s=0.25, a_c=0.20,
a_t=0.15.

Full derivation and worked examples: [`docs/RELATIONAL_GRAPH.md`](docs/RELATIONAL_GRAPH.md).

---

## Key files

### Configuration (read this first)

| File | Purpose |
|---|---|
| `backend/app/core/config.py` | pydantic `Settings`; every env-dependent value |
| `backend/app/core/constants.py` | route prefixes, media prefixes, file extensions, graph vocabulary |
| `config/settings.py` | repository facade used by Streamlit and scripts |
| `.env.example` | documented template for every variable |

### Backend core

| File | Purpose |
|---|---|
| `backend/app/main.py` | FastAPI app, CORS, static mounts, `/health` |
| `backend/app/db/session.py` | engine/session; uses `effective_database_url` |
| `backend/app/db/init.sql` | base schema for a fresh local database |
| `backend/alembic/versions/0001_graph_layer.py` | graph tables migration |

### Services

| File | Purpose |
|---|---|
| `model_service.py` | SigLIP-2 singleton (images + text) |
| `embedding_service.py` | adaptive keyframes, thumbnails, embeddings |
| `video_service.py` | upload, background indexing, clips |
| `search_service.py` | **frozen** vector-only baseline |
| `graph_extraction_service.py` | `GraphExtractor` protocol + `NullGraphExtractor` |
| `graph_service.py` | graph construction + bounded traversal |
| `graph_ranking_service.py` | four-term scoring + ablation configs |
| `graph_search_service.py` | graph-aware retrieval pipeline |

### API routes

| Route | Purpose |
|---|---|
| `POST /api/v1/videos` | upload video |
| `GET /api/v1/videos` | list videos |
| `POST /api/v1/search` | vector-only search (frozen contract) |
| `POST /api/v1/search/graph` | graph-aware search |
| `GET /api/v1/videos/{id}/graph` | full video graph |
| `POST /api/v1/search/clip/{frame_id}` | 5-second FFmpeg clip |

### Streamlit

| File | Purpose |
|---|---|
| `streamlit_app/app.py` | entry point; search, upload/library, graph explorer |
| `streamlit_app/api_client.py` | HTTP client for the backend |
| `streamlit_app/ui/results.py` | vector/graph result cards + evidence |
| `streamlit_app/ui/graph_view.py` | Plotly timeline graph |

### Evaluation & visualization

| File | Purpose |
|---|---|
| `experiments/evaluation/evaluate_retrieval.py` | main CLI |
| `experiments/evaluation/evaluate_per_video.py` | per-video CLI over the seven-video corpus |
| `experiments/evaluation/index_corpus.py` | index every video in a directory |
| `experiments/evaluation/build_7video_dataset.py` | annotations JSON → evaluation CSV |
| `experiments/evaluation/compare_models.py` | CLIP vs SigLIP vs SigLIP-2 |
| `experiments/evaluation/backbones.py` | checkpoint registry |
| `experiments/evaluation/metrics.py` | IR metrics |
| `experiments/evaluation/ranking.py` | ablation A/B/C/D |
| `experiments/evaluation/graph_metrics.py` | expansion observations |
| `experiments/evaluation/reporting.py` | CSV/JSON/Markdown |
| `experiments/visualization/plot_*.py` | figure scripts |
| `experiments/visualization/plot_per_video.py` | per-video figures for the seven-video corpus |

---

## Environment requirements

- **PostgreSQL 14+ with pgvector**, or a Supabase project with the vector
  extension.
- **Python 3.11+**.
- **FFmpeg** for clip generation.
- Optional CUDA GPU (8 GB+) for SigLIP-2; CPU works.

---

## Running

**One-file guide:** [`HOW_TO_RUN.md`](HOW_TO_RUN.md).

Short version:

```powershell
# backend
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# UI (repo root, second terminal)
streamlit run streamlit_app\app.py
```

Supabase:

```powershell
python supabase\setup.py
python supabase\setup.py --verify
```

Tests:

```powershell
cd backend
pytest -q
```

Evaluation:

```powershell
python -m experiments.evaluation.evaluate_retrieval `
    --dataset experiments/datasets/evaluation.csv --dry-run
```

---

## Configuration notes

- `SUPABASE_DB_URL` takes precedence over `DATABASE_URL` via
  `Settings.effective_database_url`.
- `.env` is loaded from the current directory and the parent directory, so the
  same file works whether the process starts at the repo root or in
  `backend/`.
- Relative `MEDIA_ROOT` / `FRAME_ROOT` / `CLIP_ROOT` resolve against the
  process working directory. Start the backend from `backend/` (as documented)
  and runtime files land in `backend/data/`.
- Do **not** duplicate route strings, media prefixes or file extensions in new
  code. Import them from `app.core.constants` (backend) or `config` (outside
  the backend).

---

## Known limitations (honest assessment)

1. **Concept layer is empty** — no detector/OCR/ASR/captioner. `DEPICTS` edges
   are never written.
2. **`ConfidenceScore` is ranking-neutral** — all nodes have confidence 1.0
   with `NullGraphExtractor`; the ablation sets the weight to 0.
3. **Weights are defaults, not tuned** — engineering choices, no optimality
   claim.
4. **Small evaluation sample** — report single observations.
5. **One video ≠ corpus** — frame-reduction/storage numbers do not generalise.
6. **Supabase Storage is not wired** — uploaded media stays on local disk.

---

## Bugs found and fixed (2026-10-19)

1. **SigLIP text encoder read the wrong token.** SigLIP pools the last sequence
   position, which is padding when `padding=True` pads to the batch maximum.
   Fixed by padding to the checkpoint's fixed length
   (`padding="max_length"`). Before: 0/6 correct answers in top 5; after: 6/6.
2. **One annotated moment counted twice.** `dataset.py` appended the same
   moment when both timestamp columns were present, halving Recall/AP. The
   loader now deduplicates.
3. **Recall@K could exceed 1.0.** Count-based metrics now count distinct
   ground-truth moments covered, not frames.

---

## Team

- Vignesh K — 23AM069
- Yogaazhaki S — 23AM072
- Deepika S — 23AM016
