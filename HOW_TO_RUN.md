# How to run the full project

One file, start to finish. **There is no Docker in this repository anymore.**
The stack is:

```
Streamlit UI (:8501)  ──HTTP──►  FastAPI (:8000)  ──►  PostgreSQL/Supabase + pgvector
                                        │
                                        └─►  SigLIP-2 model (local HF cache)
```

Two processes are enough: the backend and Streamlit. The database is either a
free Supabase project or a local PostgreSQL 14+ with `pgvector`.

---

## 0. Prerequisites

| Requirement | Why | Check |
|---|---|---|
| Python 3.11+ | backend, Streamlit, experiments | `python --version` |
| FFmpeg | 5-second result clips (optional for search) | `ffmpeg -version` |
| PostgreSQL 14+ with pgvector **or** Supabase | embeddings + graph | see §2 |
| ~2 GB disk | SigLIP-2 checkpoint | |
| GPU optional | CPU works, slower | |

Windows users: PowerShell examples are shown. Bash equivalents are at the end.

---

## 1. Create the environment

From the repository root (`D:\VideoCtrlF`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Create the runtime directories:

```powershell
New-Item -ItemType Directory -Force -Path backend\data\media, backend\data\frames, backend\data\clips, data\models | Out-Null
```

> The backend resolves `MEDIA_ROOT`, `FRAME_ROOT`, `CLIP_ROOT` relative to the
> directory it is started from. Start it from `backend\` as shown below and the
> files land in `backend\data\`.

---

## 2. Configure the database

Copy the example environment file:

```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
```

### Option A — Supabase (recommended for hosting)

1. Create a project at <https://supabase.com>.
2. Enable the **vector** extension under **Database → Extensions**.
3. Copy the **Session pooler** connection string from **Project Settings →
   Database**.
4. Fill these lines in `.env`:

```bash
SUPABASE_URL=https://<ref>.supabase.co
SUPABASE_ANON_KEY=<anon-key>
SUPABASE_SERVICE_ROLE_KEY=<service-role-key>
SUPABASE_DB_URL=postgresql+psycopg2://postgres.<ref>:<password>@<host>:5432/postgres?sslmode=require
```

5. Create the schema:

```powershell
python supabase\setup.py
python supabase\setup.py --verify
```

Full details: [`supabase/README.md`](supabase/README.md).

`SUPABASE_DB_URL` wins over `DATABASE_URL`, so the same `.env` can keep a local
fallback.

### Option B — local PostgreSQL

```powershell
# one-time, as a postgres superuser
psql -U postgres -c "CREATE USER videocontrol WITH PASSWORD 'videocontrol';"
psql -U postgres -c "CREATE DATABASE videocontrol OWNER videocontrol;"
psql -U videocontrol -d videocontrol -c "CREATE EXTENSION IF NOT EXISTS vector;"

# apply the schema
psql -U videocontrol -d videocontrol -f backend\app\db\init.sql
cd backend
alembic upgrade head
cd ..
```

Keep `DATABASE_URL` pointing at it and leave `SUPABASE_DB_URL` empty.

---

## 3. Start the backend

Open **terminal 1**, from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Check it:

```powershell
curl http://localhost:8000/health
# {"status":"ok"}
```

Interactive API docs: <http://localhost:8000/docs>.

The first search loads the SigLIP-2 checkpoint (~1.5 GB). It is cached under
`HF_HOME` (`./data/models` by default).

---

## 4. Start Streamlit

Open **terminal 2**, from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run streamlit_app\app.py
```

Open <http://localhost:8501>.

The sidebar shows **Backend connected** when the API is reachable. If it is
red, start the backend first (or check `API_BASE_URL` in `.env`).

Set `API_BASE_URL` if the backend is not on `localhost:8000`:

```bash
API_BASE_URL=http://192.168.1.20:8000
```

---

## 5. Use it

1. **Upload & library** → choose a short `.mp4` (30–60 s is ideal) → **Upload
   and index**.
2. Wait for status `ready` (press **Refresh data**). Indexing runs in a
   background task: adaptive keyframes → SigLIP-2 → pgvector → graph.
3. **Search** → type a query → choose:
   - **Graph-aware** (depth 1–3) for re-ranked results with evidence;
   - **Vector only** for the baseline.
4. **Graph explorer** → choose the video → inspect node/edge counts and the
   timeline graph. **Why this result?** on a search result shows the exact
   edges and their basis.

---

## 6. Verify the graph

```powershell
# full graph of one video
curl http://localhost:8000/api/v1/videos/<video-id>/graph

# graph-aware search
curl -X POST http://localhost:8000/api/v1/search/graph `
  -H "Content-Type: application/json" `
  -d '{\"query\":\"a person speaking\",\"top_k\":10,\"graph_depth\":2}'
```

Explanation of every node, edge and score: [`docs/RELATIONAL_GRAPH.md`](docs/RELATIONAL_GRAPH.md).

---

## 7. Tests

```powershell
cd backend
pytest -q
```

Database-backed tests are opt-in:

```powershell
$env:VIDEOCTRLF_RUN_DB_TESTS="1"
pytest -q
```

---

## 8. Evaluation (optional)

The evaluation harness does **not** need Streamlit.

```powershell
# validate annotations only (no DB, no model)
python -m experiments.evaluation.evaluate_retrieval `
    --dataset experiments/datasets/evaluation.csv --dry-run

# full study (needs an indexed video + annotations)
python -m experiments.evaluation.evaluate_retrieval `
    --dataset experiments/datasets/evaluation.csv `
    --model siglip2 --top-k 10 `
    --graph --graph-depth 2 `
    --ablation --depth-sweep --index-metrics `
    --output experiments/results/

# figures
python -m experiments.visualization.plot_recall
# ... precision, mrr, ndcg, latency, frame_reduction, ablation, comparison, sampling
```

Outputs land in `experiments/results/`. Metrics reference:
[`docs/EVALUATION.md`](docs/EVALUATION.md).

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Streamlit says backend unavailable | API not running / wrong URL | start `uvicorn`; check `API_BASE_URL` |
| `connection refused` on port 5432 | DB not running | start PostgreSQL, or use Supabase |
| `type "vector" does not exist` | pgvector not enabled | `CREATE EXTENSION vector;`, or Supabase → Extensions |
| `password authentication failed` | URL-encoded password missing | encode `@` as `%40`, `#` as `%23` |
| Supabase connection hangs | free project paused / IPv6 | resume project; use session pooler |
| Upload succeeds, indexing fails | unsupported codec / FFmpeg missing | check `error_message` in library; install FFmpeg |
| First search very slow | model cold start | wait; it is cached after first load |
| `No module named 'config'` | Streamlit started from another directory | run from repo root as shown |
| `No module named 'app'` | backend started from repo root | `cd backend` before `uvicorn` |

---

## 10. Shell equivalents (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env
python supabase/setup.py         # or psql -f backend/app/db/init.sql + alembic

# terminal 1
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# terminal 2 (repo root)
streamlit run streamlit_app/app.py
```

---

## 11. What lives where

| Path | Purpose |
|---|---|
| `backend/` | FastAPI app, services, models, tests |
| `streamlit_app/` | Streamlit UI (`app.py` entry point) |
| `config/` | shared settings + constants used by UI/scripts |
| `supabase/` | `setup.sql`, `setup.py`, Supabase guide |
| `experiments/` | evaluation + figures (`legacy/` holds old scaffolding) |
| `docs/` | relational graph, evaluation, architecture, archived audits |
| `data/` | HuggingFace model cache |
| `backend/data/` | runtime videos, thumbnails, clips |
| `legacy/frontend-react/` | archived React UI (not used) |
