# Supabase setup

VideoCtrl-F stores **everything** in one PostgreSQL database:

| Table | Contents |
|---|---|
| `videos` | upload metadata and indexing status |
| `video_frames` | retained keyframes + `vector(1152)` SigLIP-2 embeddings |
| `graph_nodes` | `VIDEO`, `SCENE`, `FRAME` (and future extractor) nodes |
| `graph_edges` | containment, temporal and measured-similarity edges |

There is no second database and no graph engine. Supabase is just managed
PostgreSQL with the `vector` extension, so the same schema works locally.

## 1. Create the project

1. Create a project at <https://supabase.com>.
2. Open **Database → Extensions** and enable **vector** (or let
   `setup.sql` do `CREATE EXTENSION IF NOT EXISTS vector`).
3. Open **Project Settings → Database** and copy a connection string.

Use the **Session pooler** URI for a long-running backend, or the direct
connection if your network allows IPv6. Keep `sslmode=require`.

```
postgresql://postgres.<project-ref>:<password>@<host>:5432/postgres?sslmode=require
```

## 2. Configure `.env`

Use [`supabase/.env.supabase.example`](.env.supabase.example) as the template
(never commit real keys):

```bash
SUPABASE_URL=https://<project-ref>.supabase.co
SUPABASE_ANON_KEY=<anon-key>
SUPABASE_SERVICE_ROLE_KEY=<service-role-key>
SUPABASE_DB_URL=postgresql+psycopg2://postgres.<project-ref>:<password>@<host>:5432/postgres?sslmode=require
```

`SUPABASE_DB_URL` takes precedence over `DATABASE_URL` in
`Settings.effective_database_url`; leave it empty to keep using local
PostgreSQL.

## 3. Create the schema

```bash
python supabase/setup.py
```

This applies `setup.sql`, enables RLS (the FastAPI backend connects as the
database owner and is the only writer), creates the HNSW index on
`video_frames.embedding`, and stamps Alembic revision `0001_graph_layer`.

Verify without changing anything:

```bash
python supabase/setup.py --verify
```

Print the SQL instead:

```bash
python supabase/setup.py --sql
```

## 4. Run the backend against Supabase

```bash
cd backend
uvicorn app.main:app --port 8000
```

The backend logs the effective database host at startup. If the connection
fails, check that:

- the password is URL-encoded (`@` → `%40`, `#` → `%23`);
- `sslmode=require` is present;
- the project's database is not paused (free projects pause when idle).

## Notes

- **Storage:** uploaded videos and thumbnails live on local disk
  (`MEDIA_ROOT`, `FRAME_ROOT`, `CLIP_ROOT`). Supabase Storage is optional and
  not required by the current code. Set `SUPABASE_STORAGE_BUCKET` only if you
  add an uploader later.
- **RLS:** the tables have RLS enabled with no public policies, so an anon key
  cannot read them through PostgREST. The backend's direct/pooler connection
  uses the owner role.
- **Migrations:** after adding an Alembic revision, run
  `cd backend && alembic upgrade head`, and update `setup.sql` so a fresh
  Supabase project can be created in one step.
