# Streamlit UI

Entry point: `app.py`.

```bash
# from the repository root, with the backend already running on :8000
streamlit run streamlit_app/app.py
```

Pages:

| Page | What it does |
|---|---|
| **Search** | vector-only or graph-aware query, with score breakdown and "Why this result?" evidence |
| **Upload & library** | upload a video, poll indexing status, inspect failures |
| **Graph explorer** | node/edge counts, Plotly timeline graph, raw nodes/edges |
| **About** | configuration in use + documentation links |

The UI is a pure HTTP client. It never imports SQLAlchemy, torch or the
backend services, so it can run on a different machine from the API:

```bash
API_BASE_URL=http://192.168.1.20:8000 streamlit run streamlit_app/app.py
```

Shared route names, media prefixes and defaults live in `config/`; the UI does
not hard-code them.
