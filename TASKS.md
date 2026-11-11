# Task completion record

This file tracks the request that produced the current repository layout and
the verification that was actually run. Statuses are honest: "code complete"
does not mean "measured against a live database" when no database was
available.

**Date:** 2026-11-02

---

## Requested tasks

| #   | Request                                            | Status  | Evidence                                                                                                                                   |
| --- | -------------------------------------------------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Read `AGENT.md`                                    | ✅ Done | Read the full 574-line file before starting.                                                                                               |
| 2   | Organise the folder structure                      | ✅ Done | Backend, Streamlit, config, Supabase, docs, experiments, scripts, `legacy/`. See §2.                                                       |
| 3   | Remove unwanted files                              | ✅ Done | Caches, logs, `dist/`, `tsbuildinfo`, Docker files, scratch `test_gpu.py`/`test.jpg`, legacy scripts moved.                                |
| 4   | Create a file explaining the relational graph      | ✅ Done | [`docs/RELATIONAL_GRAPH.md`](docs/RELATIONAL_GRAPH.md).                                                                                    |
| 5   | Host the project in Streamlit                      | ✅ Done | [`streamlit_app/app.py`](streamlit_app/app.py); 4 pages; health check + AppTest pass.                                                      |
| 6   | One file explaining how to run the full project    | ✅ Done | [`HOW_TO_RUN.md`](HOW_TO_RUN.md).                                                                                                          |
| 7   | Check all tasks completed as of now                | ✅ Done | This file + §3 verification log.                                                                                                           |
| 8   | Remove Docker and work with Streamlit              | ✅ Done | `docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile` deleted; Makefile/RUN.ps1/README/AGENT updated; React frontend archived. |
| 9   | Explain how the relational graph works             | ✅ Done | Same as #4, including schema, construction, traversal, scoring, SQL inspection.                                                            |
| 10  | Set up a file for storing the DB in Supabase       | ✅ Done | [`supabase/setup.sql`](supabase/setup.sql), [`supabase/setup.py`](supabase/setup.py), [`supabase/README.md`](supabase/README.md).          |
| 11  | Put repeated keys/values in one common config file | ✅ Done | `backend/app/core/config.py` (settings), `backend/app/core/constants.py` (shared constants), `config/` (repo facade for UI/scripts).       |

---

## 2. What changed

### 2.1 New structure

```
VideoCtrlF/
├── backend/                    FastAPI app + tests + migrations
├── streamlit_app/              NEW Streamlit UI
│   ├── app.py                  entry point (Search / Upload / Graph / About)
│   ├── api_client.py           HTTP client
│   └── ui/                     graph view + result cards
├── config/                     NEW shared settings facade
│   ├── __init__.py
│   └── settings.py
├── supabase/                   NEW database setup
│   ├── setup.sql
│   ├── setup.py
│   └── README.md
├── docs/
│   ├── RELATIONAL_GRAPH.md     NEW
│   ├── EVALUATION.md
│   ├── ARCHITECTURE.md         moved from root (historical banner)
│   ├── NATIVE_SETUP.md         moved from root (historical banner)
│   └── archive/                old audit/build docs + old README
├── experiments/
│   ├── evaluation/
│   ├── visualization/
│   └── legacy/                 old scaffolding moved here
├── legacy/frontend-react/      archived React UI
├── scripts/dev/                GPU smoke script moved out of pytest path
├── HOW_TO_RUN.md               NEW one-file run guide
├── TASKS.md                    this file
├── AGENT.md                    rewritten for the current stack
├── Readme.md                   rewritten for the current stack
├── RUN.ps1                     rewritten (no Docker/WSL/React)
└── Makefile                    rewritten (no Docker targets)
```

### 2.2 Removed

- `docker-compose.yml`
- `backend/Dockerfile`
- `frontend/Dockerfile`
- `__pycache__/`, `.pytest_cache/`
- `scripts/*.log`
- `frontend/dist/`, `frontend/tsconfig.tsbuildinfo`
- `backend/test.jpg`
- `backend/conftest.py` (only existed to ignore `test_gpu.py`; the script moved
  to `scripts/dev/`)

### 2.3 Moved (not deleted)

- `frontend/` → `legacy/frontend-react/`
- `ARCHITECTURE.md` → `docs/ARCHITECTURE.md`
- `NATIVE_SETUP.md` → `docs/NATIVE_SETUP.md`
- `MISSING_FILES.md`, `SENIOR_DEVELOPER_BUILD_PROMPT.md`,
  `docs/AUDIT_REPORT.md` → `docs/archive/`
- `experiments/evaluate.py`, `compare_siglip.py`, `plot_results.py`,
  `evaluation_dataset.csv` → `experiments/legacy/`
- `backend/test_gpu.py` → `scripts/dev/siglip_gpu_smoke.py`
- `backend/test.jpg` → `scripts/dev/siglip_gpu_smoke.jpg`

---

## 3. Verification log

| Check                | Command                                                          | Result                                                  |
| -------------------- | ---------------------------------------------------------------- | ------------------------------------------------------- |
| Python compile       | `python -m compileall config streamlit_app supabase backend/app` | ✅ OK                                                   |
| Shared config import | `python -c "import config"`                                      | ✅ `VideoCtrl-F / http://localhost:8000`                |
| Backend route table  | `python -c "from app.main import app"`                           | ✅ all 6 API routes + static mounts load                |
| Test suite           | `cd backend && python -m pytest -q`                              | ✅ **227 passed** in 157 s                              |
| Streamlit boot       | `streamlit run streamlit_app/app.py --server.headless true`      | ✅ health endpoint 200                                  |
| Streamlit pages      | `streamlit.testing.v1.AppTest`                                   | ✅ Search, Upload, Graph explorer, About — 0 exceptions |
| UI components        | AppTest with sample graph/result payloads                        | ✅ 0 exceptions (Plotly + score cards)                  |
| Supabase SQL         | `python supabase/setup.py --sql`                                 | ✅ prints complete DDL                                  |

### Not verified (requires credentials/data)

| Check                                                    | Why                                                                  |
| -------------------------------------------------------- | -------------------------------------------------------------------- |
| Applying `supabase/setup.sql` to a live Supabase project | No `SUPABASE_DB_URL` configured in this environment.                 |
| Upload → index → graph against a live DB                 | No reachable PostgreSQL + pgvector instance.                         |
| Live graph search / evaluation numbers                   | Same reason; the harness reports `N/A` rather than inventing values. |

To complete these, follow [`HOW_TO_RUN.md`](HOW_TO_RUN.md) §2, then run
`python supabase/setup.py` and upload a video through the UI.

---

## 4. Notes for future contributors

- Add new route names, media prefixes or accepted file types to
  `backend/app/core/constants.py`, not inline.
- Add new environment-dependent values to `backend/app/core/config.py` and
  document them in `.env.example`.
- Import `config` (not `os.environ`) from anything outside the backend.
- Keep `backend/app/services/search_service.py` frozen: it is the vector
  baseline used by the ablation.
- There is no concept extractor. Do not write `DEPICTS` edges without a real
  extractor; the graph's honesty guarantee depends on it.
