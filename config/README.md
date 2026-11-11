# Shared configuration

This package exists so that nothing outside the backend reads `os.environ`
directly or repeats a route name, media prefix or file extension.

```
config/
├── __init__.py     re-exports the public names
└── settings.py     adds backend/ to sys.path, loads app.core.config.Settings,
                    exposes URL helpers and all shared constants
```

## Use it

```python
from config import settings, ENDPOINTS, API_BASE_URL, api_url, media_url

settings.SUPABASE_DB_URL          # database override (empty = use DATABASE_URL)
settings.GRAPH_MAX_DEPTH          # graph caps
api_url(ENDPOINTS["graph_search"])# absolute backend URL
media_url("/media/frames/...")    # absolute static URL
```

## Where values belong

| Kind of value | File |
|---|---|
| environment-dependent (URLs, keys, thresholds, weights) | `backend/app/core/config.py` |
| fixed vocabulary / routes / extensions / colours | `backend/app/core/constants.py` |
| use from Streamlit or scripts | `config/settings.py` |

`.env.example` documents every environment variable. Add a new setting to
`Settings` and to `.env.example` at the same time.
