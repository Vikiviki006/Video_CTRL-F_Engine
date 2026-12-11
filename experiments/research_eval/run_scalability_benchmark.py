"""Enhancement 6: PostgreSQL + pgvector Exact vs. HNSW scalability benchmark (1k to 100k vectors)."""
from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.session import SessionLocal
from experiments.evaluation.metrics import latency_stats

OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "08_Scalability"
SCALES = [1000, 5000, 10000, 50000, 100000]
DIM = 1152
NUM_QUERIES = 20
TOP_K = 10


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _vec_str(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def _copy_vectors(raw_conn, vectors: np.ndarray, chunk_size: int = 2500) -> None:
    cur = raw_conn.cursor()
    n = vectors.shape[0]
    for start in range(0, n, chunk_size):
        buf = io.StringIO()
        for row in vectors[start : start + chunk_size]:
            buf.write(_vec_str(row))
            buf.write("\n")
        buf.seek(0)
        cur.copy_from(buf, "bench_vectors", columns=("embedding",))
    raw_conn.commit()
    cur.close()


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), p))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scales", type=str, default="", help="Comma-separated scales")
    args = parser.parse_args()
    scales = [int(x) for x in args.scales.split(",") if x.strip()] if args.scales else SCALES

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # Pre-generate 20 normalized query vectors
    q_vecs = rng.standard_normal((NUM_QUERIES, DIM)).astype(np.float32)
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)
    q_strs = [_vec_str(q) for q in q_vecs]

    db = SessionLocal()
    raw_conn = db.get_bind().raw_connection()
    try:
        # 1. Inspect PostgreSQL / pgvector configuration
        pg_ver = db.execute(text("SELECT version()")).scalar()
        pgv_ver = db.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'")).scalar()
        shared_buf = db.execute(text("SHOW shared_buffers")).scalar()
        work_mem = db.execute(text("SHOW work_mem")).scalar()
        maint_work_mem = db.execute(text("SHOW maintenance_work_mem")).scalar()
        db.execute(text("SELECT '[0]'::vector")).scalar()
        try:
            ef_search = db.execute(text("SHOW hnsw.ef_search")).scalar()
        except Exception:
            db.rollback()
            ef_search = "40 (pgvector default)"
        existing_idx = db.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename='video_frames'")
        ).fetchall()

        cfg_lines = [
            f"PostgreSQL Version: {pg_ver}",
            f"pgvector Extension Version: {pgv_ver}",
            f"shared_buffers: {shared_buf}",
            f"work_mem: {work_mem}",
            f"maintenance_work_mem: {maint_work_mem}",
            f"hnsw.ef_search (default): {ef_search}",
            f"Benchmark Embedding Dimension: {DIM}",
            "HNSW Index Parameters: m=16, ef_construction=64, opclass=vector_cosine_ops",
            f"Benchmark Scales: {SCALES}",
            f"Queries per Scale: {NUM_QUERIES}, top_k={TOP_K}",
            "",
            "Existing video_frames Indexes:",
        ]
        for idx_name, idx_def in existing_idx:
            cfg_lines.append(f"  - {idx_name}: {idx_def}")
        (OUT_DIR / "database_configuration.txt").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

        # 2. Create clean benchmark table
        cur = raw_conn.cursor()
        cur.execute("DROP TABLE IF EXISTS bench_vectors;")
        cur.execute(f"CREATE TABLE bench_vectors (id BIGSERIAL PRIMARY KEY, embedding vector({DIM}) NOT NULL);")
        raw_conn.commit()
        cur.close()

        scalability_rows: List[Dict[str, Any]] = []
        exact_vs_hnsw_rows: List[Dict[str, Any]] = []
        current_count = 0

        for target_n in scales:
            delta = target_n - current_count
            if delta > 0:
                print(f"Inserting {delta} vectors (target={target_n})...")
                vecs = rng.standard_normal((delta, DIM)).astype(np.float32)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                _copy_vectors(raw_conn, vecs)
                current_count = target_n

            cur = raw_conn.cursor()
            cur.execute("ANALYZE bench_vectors;")
            raw_conn.commit()

            # Exact search (no HNSW index present yet)
            exact_lat_ms: List[float] = []
            exact_top_k: List[set] = []
            for qs in q_strs:
                t0 = time.perf_counter()
                cur.execute(
                    f"SELECT id FROM bench_vectors ORDER BY embedding <=> %s::vector LIMIT {TOP_K};",
                    (qs,),
                )
                rows = cur.fetchall()
                exact_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                exact_top_k.append({r[0] for r in rows})

            # Build HNSW index
            t_idx0 = time.perf_counter()
            cur.execute(
                "CREATE INDEX idx_bench_hnsw ON bench_vectors USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);"
            )
            raw_conn.commit()
            idx_build_s = time.perf_counter() - t_idx0

            # HNSW search
            cur.execute("SET LOCAL enable_seqscan = off;")
            cur.execute("SET LOCAL hnsw.ef_search = 40;")
            hnsw_lat_ms: List[float] = []
            recalls: List[float] = []
            for qi, qs in enumerate(q_strs):
                t0 = time.perf_counter()
                cur.execute(
                    f"SELECT id FROM bench_vectors ORDER BY embedding <=> %s::vector LIMIT {TOP_K};",
                    (qs,),
                )
                rows = cur.fetchall()
                hnsw_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                got = {r[0] for r in rows}
                recalls.append(len(got & exact_top_k[qi]) / float(TOP_K))
            raw_conn.commit()

            # Storage sizes
            cur.execute("SELECT pg_relation_size('bench_vectors'), pg_relation_size('idx_bench_hnsw'), pg_total_relation_size('bench_vectors'), pg_database_size(current_database());")
            tbl_bytes, idx_bytes, tot_bytes, db_bytes = cur.fetchone()

            # Drop HNSW index before next scale insert
            cur.execute("DROP INDEX idx_bench_hnsw;")
            raw_conn.commit()
            cur.close()

            ex_stats = latency_stats(exact_lat_ms)
            hn_stats = latency_stats(hnsw_lat_ms)
            mean_recall = float(np.mean(recalls))
            speedup = ex_stats["avg_ms"] / max(hn_stats["avg_ms"], 1e-6)

            scalability_rows.append({
                "num_vectors": target_n,
                "index_build_time_s": round(idx_build_s, 3),
                "table_size_mb": round(tbl_bytes / (1024 * 1024), 2),
                "hnsw_index_size_mb": round(idx_bytes / (1024 * 1024), 2),
                "total_relation_mb": round(tot_bytes / (1024 * 1024), 2),
                "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                "exact_avg_ms": round(ex_stats["avg_ms"], 3),
                "exact_p95_ms": round(_percentile(exact_lat_ms, 95), 3),
                "exact_p99_ms": round(_percentile(exact_lat_ms, 99), 3),
                "hnsw_avg_ms": round(hn_stats["avg_ms"], 3),
                "hnsw_p95_ms": round(_percentile(hnsw_lat_ms, 95), 3),
                "hnsw_p99_ms": round(_percentile(hnsw_lat_ms, 99), 3),
                "hnsw_recall@10_vs_exact": round(mean_recall, 4),
                "speedup_x": round(speedup, 2),
            })

            exact_vs_hnsw_rows.append({
                "num_vectors": target_n,
                "search_mode": "Exact (Sequential Scan)",
                "avg_latency_ms": round(ex_stats["avg_ms"], 3),
                "p95_latency_ms": round(_percentile(exact_lat_ms, 95), 3),
                "p99_latency_ms": round(_percentile(exact_lat_ms, 99), 3),
                "recall@10_vs_exact": 1.0,
            })
            exact_vs_hnsw_rows.append({
                "num_vectors": target_n,
                "search_mode": "HNSW (m=16, ef_construction=64, ef_search=40)",
                "avg_latency_ms": round(hn_stats["avg_ms"], 3),
                "p95_latency_ms": round(_percentile(hnsw_lat_ms, 95), 3),
                "p99_latency_ms": round(_percentile(hnsw_lat_ms, 99), 3),
                "recall@10_vs_exact": round(mean_recall, 4),
            })

            _write_csv(OUT_DIR / "scalability_results.csv", scalability_rows)
            _write_csv(OUT_DIR / "exact_vs_hnsw.csv", exact_vs_hnsw_rows)

            print(
                f"N={target_n}: build={idx_build_s:.2f}s, exact={ex_stats['avg_ms']:.2f}ms, "
                f"hnsw={hn_stats['avg_ms']:.2f}ms, speedup={speedup:.2f}x, recall@10={mean_recall:.4f}, "
                f"idx_size={idx_bytes/(1024*1024):.1f}MB"
            )

        _write_csv(OUT_DIR / "scalability_results.csv", scalability_rows)
        _write_csv(OUT_DIR / "exact_vs_hnsw.csv", exact_vs_hnsw_rows)
        print(f"Saved scalability results to {OUT_DIR}")
    finally:
        try:
            cur = raw_conn.cursor()
            cur.execute("DROP TABLE IF EXISTS bench_vectors;")
            raw_conn.commit()
            cur.close()
        except Exception:
            pass
        raw_conn.close()
        db.close()


if __name__ == "__main__":
    main()
