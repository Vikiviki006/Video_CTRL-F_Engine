# VideoCtrl-F

**Adaptive keyframe + SigLIP-2 semantic video retrieval, extended with a
relational graph layer and graph-aware re-ranking.**

Upload a video. It is decoded into adaptive keyframes, each keyframe is embedded
with SigLIP-2 (1152-d), and the embeddings are indexed in PostgreSQL + pgvector.
A text query is embedded in the same space and the closest frames are returned
as timestamps and clips. Each video also gets a **relational graph** — scenes,
frames and measured frame-to-frame similarity — which re-ranks results and shows
*why* each one was returned.

The UI is **Streamlit**. There is **no Docker** in this repository.

---

## Quick start

```powershell
# 1. environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt

# 2. configuration
Copy-Item .env.example .env -ErrorAction SilentlyContinue   # keep an existing .env
#    Option A (Supabase): fill SUPABASE_DB_URL, then:
python supabase\setup.py
#    Option B (local PostgreSQL): see HOW_TO_RUN.md §2

# 3. backend (terminal 1)
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 4. UI (terminal 2, repo root)
streamlit run streamlit_app\app.py
```

- UI: <http://localhost:8501>
- API: <http://localhost:8000>
- API docs: <http://localhost:8000/docs>

Full instructions, troubleshooting and shell equivalents:
**[`HOW_TO_RUN.md`](HOW_TO_RUN.md)**.

---

## What the graph does

```
VIDEO ──CONTAINS──► SCENE ──CONTAINS──► FRAME
  ▲                   ▲                   │
  │                   └────BELONGS_TO─────┘
  │                                       ├── FOLLOWED_BY / PRECEDES  (time)
  │                                       └── SIMILAR_TO              (measured cosine)
FRAME ──DEPICTS──► OBJECT / TEXT / CONCEPT  (only with a real extractor)
```

Every edge records a `basis`: deterministic containment, real timestamp
ordering, or measured cosine similarity. A search expands the graph from the
pgvector candidates under **hard depth and node caps**, then re-ranks with:

```
FinalScore = (α·Vector + β·Graph + γ·Temporal + δ·Confidence) / (α+β+γ+δ)
```

Defaults: α=0.65, β=0.20, γ=0.10, δ=0.05.

Full explanation: **[`docs/RELATIONAL_GRAPH.md`](docs/RELATIONAL_GRAPH.md)**.

---

## Repository structure

```
VideoCtrlF/
├── backend/                  FastAPI app, services, models, tests
│   ├── app/
│   │   ├── main.py           app factory, CORS, static mounts, /health
│   │   ├── core/             config.py + constants.py (single source of truth)
│   │   ├── db/               engine/session + init.sql
│   │   ├── models/           Video, VideoFrame, GraphNode, GraphEdge
│   │   ├── schemas/          request/response contracts
│   │   ├── controllers/      thin HTTP error mapping
│   │   ├── services/         embedding, search, graph build/traverse/rank
│   │   └── api/v1/           routers
│   ├── alembic/              versioned migrations
│   └── tests/                pure-logic + opt-in DB tests
├── streamlit_app/            Streamlit UI (app.py entry point)
│   ├── api_client.py         HTTP client for the backend
│   └── ui/                   graph view + result cards
├── config/                   shared settings/constants for UI + scripts
├── supabase/                 setup.sql, setup.py, Supabase guide
├── experiments/              evaluation + figures (legacy/ archived)
├── docs/                     graph, evaluation, architecture, archive
├── scripts/                  bootstrap/dev helpers
├── legacy/frontend-react/    archived React UI (not used)
├── HOW_TO_RUN.md             the one-file run guide
├── TASKS.md                  request-by-request completion record
├── AGENT.md                  agent/developer notes
└── README.md
```

---

## Three flows

1. **Indexing** — video → adaptive keyframes → SigLIP-2 embeddings → pgvector +
   relational graph, all in one background task.
2. **Vector search (baseline)** — text → SigLIP-2 text embedding → pgvector
   top-K → temporal grouping → results.
3. **Graph search** — text → pgvector candidates → bounded graph expansion →
   four-term re-ranking → results + evidence.

`graph_depth = 0` reproduces the vector-only ordering through the same code
path, which is the evaluation control condition.

---

## Configuration

All settings live in `backend/app/core/config.py` and are read from `.env`.
Repeated route names, media prefixes, accepted file types and graph vocabulary
live in `backend/app/core/constants.py`; the UI and scripts import them through
`config/`.

Key values:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | local PostgreSQL | used when `SUPABASE_DB_URL` is empty |
| `SUPABASE_DB_URL` | empty | Supabase Postgres URI (takes precedence) |
| `API_BASE_URL` | `http://localhost:8000` | Streamlit → backend |
| `MODEL_NAME` | `google/siglip2-so400m-patch14-384` | SigLIP-2 checkpoint |
| `GRAPH_ENABLED` | `true` | master switch |
| `GRAPH_MAX_DEPTH` | `2` | hard hop cap |
| `GRAPH_MAX_NODES` | `200` | hard node cap |
| `GRAPH_SIMILARITY_THRESHOLD` | `0.80` | minimum measured cosine for `SIMILAR_TO` |

See `.env.example` for every variable and
[`docs/RELATIONAL_GRAPH.md`](docs/RELATIONAL_GRAPH.md) §7 for the graph ones.

---

## Testing

```powershell
cd backend
pytest -q
```

Database-backed tests are opt-in with `VIDEOCTRLF_RUN_DB_TESTS=1`. Pure-logic
tests (traversal bounds, scoring, metrics, reporting) need no database.

---

## Evaluation

```powershell
python -m experiments.evaluation.evaluate_retrieval `
    --dataset experiments/datasets/evaluation.csv --dry-run

python -m experiments.evaluation.evaluate_retrieval `
    --dataset experiments/datasets/evaluation.csv `
    --model siglip2 --top-k 10 --graph --graph-depth 2 `
    --ablation --depth-sweep --index-metrics `
    --output experiments/results/
```

Metrics reference: [`docs/EVALUATION.md`](docs/EVALUATION.md). The summary is
generated from the same rows as the CSVs, and absent measurements are reported
as `N/A` rather than invented.

---

## Known limitations

1. **No concept layer** — no detector, OCR, ASR or captioner. `DEPICTS` edges
   are never written. Graph signal is structural + temporal + similarity only.
2. **`ConfidenceScore` is ranking-neutral** in the shipped configuration
   (`NullGraphExtractor`, all confidences 1.0).
3. **Weights are engineering defaults**, not tuned or claimed optimal.
4. **Small evaluation sample** — report single observations, not benchmarks.
5. **Media is on local disk** — Supabase Storage is not wired into the upload
   path yet.

The honest position: the architecture is implemented, testable and
instrumented. It is not claimed to outperform the vector baseline until the
evaluation numbers exist.

---

## Documentation map

| Document | Contents |
|---|---|
| [`HOW_TO_RUN.md`](HOW_TO_RUN.md) | complete setup and run guide |
| [`docs/RELATIONAL_GRAPH.md`](docs/RELATIONAL_GRAPH.md) | graph construction, traversal, scoring, SQL inspection |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | every metric, defined mathematically |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | architecture reference (historical, pre-Streamlit) |
| [`supabase/README.md`](supabase/README.md) | Supabase project + schema setup |
| [`TASKS.md`](TASKS.md) | what was requested and what was completed |
| [`docs/archive/`](docs/archive/) | earlier audit/build documents, kept for history |

---

## Team

- Vignesh K — 23AM069
- Yogaazhaki S — 23AM072
- Deepika S — 23AM016
