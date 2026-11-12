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
| Git | pulling the repository | `git --version` |
| FFmpeg | 5-second result clips (optional for search) | `ffmpeg -version` |
| PostgreSQL 14+ with pgvector **or** Supabase | embeddings + graph | see §2 |
| ~6 GB disk | SigLIP-2 checkpoint (~4.3 GB) + torch + thumbnails | |
| GPU optional | CPU works (~0.2–1 s per frame batch); CUDA recommended for long videos | §1.3 |

Windows users: PowerShell examples are shown. Bash equivalents are at the end.

---

## 1. Fresh install (after pulling from git)

This is the complete path for a machine that has never run the project, or an
existing checkout after `git pull` that has a new `requirements.txt`.

### 1.1 Create the virtual environment

From the repository root (`D:\VideoCtrlF`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

> **`python` resolves to the wrong interpreter?** A stray `python.exe` on
> `PATH` (for example in `D:\Scripts`) shadows the venv in terminals where the
> venv is not activated. Always run `.venv\Scripts\python.exe` explicitly, or
> remove the stray entry from `PATH`.

### 1.2 Install the Python dependencies

```powershell
pip install -r backend\requirements.txt
```

On Windows this installs the **CPU** build of torch (`pip install torch` on
Windows = CPU-only). See the next section to switch to CUDA.

### 1.3 (Optional, recommended) torch with CUDA

The model auto-selects `cuda` when available, so a GPU makes indexing
noticeably faster for long videos. Install the CUDA build **before** running
`pip install -r backend\requirements.txt` (the `torch>=2.2.0` pin is then
already satisfied and pip will not replace it):

```powershell
# activate the venv first
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r backend\requirements.txt
```

Requires an NVIDIA driver recent enough for CUDA 12.8. Verify:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
# example: 2.14.0+cu128 True NVIDIA GeForce RTX 4070
```

If `torch.cuda.is_available()` prints `False` while the version ends in
`+cu128`, update the NVIDIA driver.

> The backend logs the chosen device at startup: `Loading SigLIP-2 model … on
> cuda` (or `cpu`). Nothing to configure — the switch is automatic.

### 1.4 Runtime directories

```powershell
New-Item -ItemType Directory -Force -Path backend\data\media, backend\data\frames, backend\data\clips, data\models | Out-Null
```

> Relative `MEDIA_ROOT`, `FRAME_ROOT` and `CLIP_ROOT` values resolve against
> `backend\` (that is where the media mounts and the static files live);
> `HF_HOME` resolves against the repository root, so the model cache is
> `D:\VideoCtrlF\data\models`. You never have to start the backend from a
> particular directory.

### 1.5 Configure the environment file

```powershell
Copy-Item .env.example .env
```

Then fill in the database section (§2) and check:

```bash
API_BASE_URL=http://localhost:8000
HF_HOME=./data/models
MODEL_NAME=google/siglip2-so400m-patch14-384
```

### 1.6 Download the SigLIP-2 checkpoint (once)

Either let the backend do it on first use (automatic), or pre-download so the
first search is not blocked by a 4.3 GB download:

```powershell
$env:HF_HOME = "$PWD\data\models"
$env:HF_HUB_DISABLE_XET = "1"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('google/siglip2-so400m-patch14-384'))"
```

`HF_HUB_DISABLE_XET=1` matters on flaky networks: the xet transfer backend can
stall forever (HEAD succeeds, body never arrives). The backend sets this
automatically from `app/core/config.py`; setting it here just makes the manual
download use the same robust path.

---

## 2. Configure the database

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

Full details: [`supabase/README.md`](supabase/README.md). `SUPABASE_DB_URL`
wins over `DATABASE_URL`, so the same `.env` can keep a local fallback.

### Option B — local PostgreSQL

#### 2B.1 Install PostgreSQL and pgvector

PostgreSQL's Windows installer and StackBuilder do **not** include pgvector.
After installing PostgreSQL 14+:

- **Prebuilt binaries (no compiler needed).** Download the zip matching your
  PostgreSQL major version from the community build
  <https://github.com/andreiramani/pgvector_pgsql_windows/releases>, extract,
  and copy `lib\vector.dll` into PostgreSQL's `lib\` directory and
  `share\extension\*` into its `share\extension\` directory (an admin prompt
  is required for `C:\Program Files\PostgreSQL\...`), then restart the
  `postgresql-x64-NN` service. Unofficial build — review before trusting.
- **Build from source (official way).** Install Visual Studio 2022 Build Tools
  with the *Desktop development with C++* workload, then from an **x64 Native
  Tools Command Prompt for VS** run as administrator:

  ```bat
  set "PGROOT=C:\Program Files\PostgreSQL\18"
  cd %TEMP%
  git clone --branch v0.8.7 https://github.com/pgvector/pgvector.git
  cd pgvector
  nmake /F Makefile.win
  nmake /F Makefile.win install
  ```

Verify the files landed (`share\extension\vector.control` exists), restart the
service, then create the application database and roles **as a superuser**
(e.g. `psql -U postgres` or pgAdmin):

```sql
CREATE USER videocontrol WITH PASSWORD 'videocontrol';   -- app role (non-superuser)
CREATE DATABASE ctrlfinder OWNER videocontrol;
```

Enabling the extension itself needs superuser rights (run once, connected as
`postgres`):

```sql
\c ctrlfinder
CREATE EXTENSION IF NOT EXISTS vector;
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';  -- 0.8.x
```

#### 2B.2 Point the backend at it

In `.env` leave `SUPABASE_DB_URL` empty and set:

```bash
DATABASE_URL=postgresql+psycopg2://videocontrol:videocontrol@localhost:5432/ctrlfinder
```

Percent-encode special characters in the password (`@` → `%40`, `#` → `%23`).

---

## 3. Apply the schema (both options)

One command creates every table, index and the alembic stamp, idempotently:

```powershell
python supabase\setup.py
python supabase\setup.py --verify
```

`--verify` must print **`VERIFY: all 14 checks PASSED`** (tables, `vector(1152)`
column, HNSW cosine index, graph indexes, alembic version, pgvector round-trip).
`SUPABASE_DB_URL` or `DATABASE_URL` is read from `.env`.

If the extension is missing the script fails with
`extension "vector" is not available` — go back to §2B.1.

Do **not** run `backend\app\db\init.sql` manually; `setup.py` supersedes it.
Alembic is only needed for schema *evolution* of an already-migrated database
(`cd backend && alembic upgrade head`).

---

## 4. Start the backend

Open **terminal 1**:

```powershell
.\.venv\Scripts\Activate.ps1
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Wait for **`Application startup complete`** — if the log stops before that,
the startup (database reconciliation) is blocked; see Troubleshooting.

Check it:

```powershell
curl http://localhost:8000/health          # {"status":"ok"}
curl http://localhost:8000/health/db       # {"status":"ok","database":{...}}
```

Interactive API docs: <http://localhost:8000/docs>.

---

## 5. Start Streamlit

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

## 6. Use it

1. **Upload & library** → choose a short `.mp4` (30–60 s is ideal) → **Upload
   and index**.
2. The page follows the pipeline **live**: `Uploading… → queued → ⚙️
   processing (keyframes, SigLIP-2 embeddings, graph) → ✅ ready`. While any
   video is indexing the library table auto-refreshes every ~4 s; you can
   leave the page, indexing continues in the backend.
3. **Search** → type a query → choose:
   - **Graph-aware** (depth 1–3) for re-ranked results with evidence;
   - **Vector only** for the baseline.

   SigLIP-2 cosine scores have a narrow range (roughly −0.1 … +0.35). Queries
   that *describe the pixels* ("aerial view of a street with parked cars")
   score ~0.15–0.35; unrelated ones land near or below 0. 0.05–0.1 is a weak
   but real match, not a malfunction.
4. **Graph explorer** → choose the video → inspect node/edge counts and the
   timeline graph. **Why this result?** on a search result shows the exact
   edges and their basis.

---

## 7. Verify the graph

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

## 8. Tests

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

## 9. Evaluation (optional)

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

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Streamlit says backend unavailable | API not running / wrong URL | start `uvicorn`; check `API_BASE_URL` |
| `connection refused` on port 5432 | DB not running | start PostgreSQL, or use Supabase |
| `type "vector" does not exist` / `extension "vector" is not available` | pgvector not installed *on the server* | install the extension files (§2B.1), restart the service, `CREATE EXTENSION vector` as superuser |
| `permission denied to create extension` | the app role is not a superuser | run `CREATE EXTENSION vector` once as `postgres` (psql/pgAdmin), then use the app role |
| `relation "videos" does not exist` | schema never applied to this database | `python supabase\setup.py` (§3) |
| Backend log never reaches `Application startup complete` | startup hangs inside a session call | all known causes fixed; if it recurs, `py-spy dump --pid <uvicorn-pid>` shows the blocking frame |
| Model download stalls at 0 bytes / dies mid-file | HF **xet** transfer backend hangs on some networks | already disabled in code (`HF_HUB_DISABLE_XET=1` in `app/core/config.py`); for manual downloads export it, and re-run — downloads resume |
| `password authentication failed` | URL-encoded password missing | encode `@` as `%40`, `#` as `%23` |
| Supabase connection hangs | free project paused / IPv6 | resume project; use session pooler |
| Upload succeeds, indexing fails | unsupported codec / FFmpeg missing | check `error_message` in library; install FFmpeg |
| First search slow (≈1 min) | model cold start | wait; it stays loaded until the process restarts |
| `ImageMixin.image() got an unexpected keyword argument 'use_container_width'` | Streamlit < 1.40 | already fixed via a fallback in `streamlit_app/ui/results.py`; or upgrade Streamlit |
| `No module named 'config'` | Streamlit started from another directory | run from repo root as shown |
| `No module named 'app'` | backend started from repo root | `cd backend` before `uvicorn` |

---

## 11. Shell equivalents (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt       # Linux: PyPI torch already ships CUDA
cp .env.example .env
python supabase/setup.py && python supabase/setup.py --verify

# terminal 1
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# terminal 2 (repo root)
streamlit run streamlit_app/app.py
```

(On Linux, apt/dnf users: `sudo apt install postgresql-<NN>-pgvector`; macOS
Homebrew: `brew install pgvector`.)

---

## 12. What lives where

| Path | Purpose |
|---|---|
| `backend/` | FastAPI app, services, models, tests |
| `backend/data/` | runtime videos, thumbnails, clips (media paths resolve here) |
| `streamlit_app/` | Streamlit UI (`app.py` entry point) |
| `config/` | shared settings + constants used by UI/scripts |
| `supabase/` | `setup.sql`, `setup.py`, Supabase guide |
| `experiments/` | evaluation + figures (`legacy/` holds old scaffolding) |
| `docs/` | relational graph, evaluation, architecture, archived audits |
| `data/models/` | HuggingFace model cache (`HF_HOME`) |
| `legacy/frontend-react/` | archived React UI (not used) |
