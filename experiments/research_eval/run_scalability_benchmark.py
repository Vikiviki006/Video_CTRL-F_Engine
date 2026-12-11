"""Enhancement 6: PostgreSQL + pgvector Exact vs. HNSW scalability benchmark (1k to 50k+ vectors)."""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.db.session import get_engine
from experiments.evaluation.metrics import latency_stats

OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "08_Scalability"
DEFAULT_SCALES = [1000, 5000, 10000, 25000, 50000]
DIM = 1152
DEFAULT_NUM_QUERIES = 20
DEFAULT_TOP_K = 10

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("scalability_benchmark")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _vec_str(v: np.ndarray) -> str:
    return "[" + ",".join(map(str, np.round(v, 6).tolist())) + "]"


def _copy_vectors(raw_conn: Any, vectors: np.ndarray, batch_size: int = 5000) -> float:
    """Bulk-insert vectors using PostgreSQL COPY FROM in configurable batches."""
    t0 = time.perf_counter()
    cur = raw_conn.cursor()
    n = vectors.shape[0]
    rounded = np.round(vectors, 6)
    for start in range(0, n, batch_size):
        chunk = rounded[start : start + batch_size]
        buf = io.StringIO()
        for row in chunk.tolist():
            buf.write("[" + ",".join(map(str, row)) + "]\n")
        buf.seek(0)
        cur.copy_from(buf, "bench_vectors", columns=("embedding",))
    raw_conn.commit()
    cur.close()
    return time.perf_counter() - t0


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=np.float64), p))


def _extract_plan_node(plan_json: Any) -> Tuple[str, float]:
    """Return top-level scan/limit node type and execution time (ms) from EXPLAIN JSON."""
    root = plan_json[0] if isinstance(plan_json, list) else plan_json
    exec_ms = float(root.get("Execution Time", 0.0))
    node = root.get("Plan", {})
    nodes: List[str] = []
    cur = node
    while isinstance(cur, dict):
        nt = cur.get("Node Type", "")
        idx_name = cur.get("Index Name")
        if idx_name:
            nodes.append(f"{nt}({idx_name})")
        elif nt:
            nodes.append(nt)
        plans = cur.get("Plans")
        cur = plans[0] if isinstance(plans, list) and plans else None
    return " -> ".join(nodes), exec_ms


def _run_explain(cur: Any, query_vec: str, top_k: int) -> Tuple[str, float]:
    cur.execute(
        f"EXPLAIN (ANALYZE, FORMAT JSON) SELECT id FROM bench_vectors ORDER BY embedding <=> %s::vector LIMIT {top_k};",
        (query_vec,),
    )
    res = cur.fetchone()[0]
    return _extract_plan_node(res)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhancement 6: PostgreSQL + pgvector scalability benchmark.")
    parser.add_argument("--scales", type=str, default="", help="Comma-separated vector counts (default: 1000,5000,10000,25000,50000)")
    parser.add_argument("--num-queries", type=int, default=DEFAULT_NUM_QUERIES)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--batch-size", type=int, default=5000, help="COPY batch size")
    parser.add_argument("--maintenance-work-mem", type=str, default="512MB", help="maintenance_work_mem for HNSW build")
    parser.add_argument("--ef-search", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true", help="Restart from scratch instead of resuming completed scales")
    args = parser.parse_args()

    scales = sorted(int(x.strip()) for x in args.scales.split(",") if x.strip()) if args.scales else DEFAULT_SCALES
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    q_vecs = rng.standard_normal((args.num_queries, DIM)).astype(np.float32)
    q_vecs /= np.linalg.norm(q_vecs, axis=1, keepdims=True)
    q_strs = [_vec_str(q) for q in q_vecs]

    scalability_csv = OUT_DIR / "scalability_results.csv"
    exact_vs_hnsw_csv = OUT_DIR / "exact_vs_hnsw.csv"
    exec_log_csv = OUT_DIR / "scalability_execution_log.csv"
    summary_json = OUT_DIR / "scalability_summary.json"

    scalability_rows: List[Dict[str, Any]] = []
    exact_vs_hnsw_rows: List[Dict[str, Any]] = []
    exec_rows: List[Dict[str, Any]] = []
    done_scales: set[int] = set()

    if not args.no_resume and scalability_csv.exists():
        with open(scalability_csv, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "COMPLETED":
                    scalability_rows.append(r)
                    done_scales.add(int(r["num_vectors"]))
        if done_scales and exact_vs_hnsw_csv.exists():
            with open(exact_vs_hnsw_csv, "r", encoding="utf-8", newline="") as f:
                exact_vs_hnsw_rows = [r for r in csv.DictReader(f) if int(r["num_vectors"]) in done_scales]
        if done_scales and exec_log_csv.exists():
            with open(exec_log_csv, "r", encoding="utf-8", newline="") as f:
                exec_rows = [r for r in csv.DictReader(f) if int(r["num_vectors"]) in done_scales]

    try:
        engine = get_engine()
        conn = engine.connect()
    except Exception as exc:
        logger.error("Database connection failed: %s", exc)
        exec_rows.append({
            "num_vectors": 0,
            "status": "FAILED",
            "insert_time_s": 0.0,
            "index_build_time_s": 0.0,
            "exact_total_s": 0.0,
            "hnsw_total_s": 0.0,
            "exact_plan": "",
            "hnsw_plan": "",
            "error": str(exc),
        })
        _write_csv(exec_log_csv, exec_rows)
        sys.exit(1)

    raw_conn = conn.connection.driver_connection
    try:
        pg_ver = conn.execute(text("SELECT version()")).scalar()
        pgv_ver = conn.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'")).scalar()
        shared_buf = conn.execute(text("SHOW shared_buffers")).scalar()
        work_mem = conn.execute(text("SHOW work_mem")).scalar()
        maint_work_mem = conn.execute(text("SHOW maintenance_work_mem")).scalar()
        conn.execute(text("SELECT '[0]'::vector")).scalar()
        try:
            ef_search_default = conn.execute(text("SHOW hnsw.ef_search")).scalar()
        except Exception:
            conn.rollback()
            ef_search_default = "40 (pgvector default)"
        existing_idx = conn.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename='video_frames'")
        ).fetchall()

        cfg_lines = [
            f"PostgreSQL Version: {pg_ver}",
            f"pgvector Extension Version: {pgv_ver}",
            f"shared_buffers: {shared_buf}",
            f"work_mem: {work_mem}",
            f"maintenance_work_mem (session default): {maint_work_mem}",
            f"maintenance_work_mem (index build): {args.maintenance_work_mem}",
            f"hnsw.ef_search (default): {ef_search_default}",
            f"Benchmark Embedding Dimension: {DIM}",
            "HNSW Index Parameters: m=16, ef_construction=64, opclass=vector_cosine_ops",
            f"Benchmark Scales: {scales}",
            f"Queries per Scale: {args.num_queries}, top_k={args.top_k}",
            "",
            "Existing video_frames Indexes:",
        ]
        for idx_name, idx_def in existing_idx:
            cfg_lines.append(f"  - {idx_name}: {idx_def}")
        (OUT_DIR / "database_configuration.txt").write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

        cur = raw_conn.cursor()
        cur.execute("DROP TABLE IF EXISTS bench_vectors;")
        cur.execute(f"CREATE TABLE bench_vectors (id BIGSERIAL PRIMARY KEY, embedding vector({DIM}) NOT NULL);")
        raw_conn.commit()
        cur.close()

        current_count = 0
        cumulative_insert_s = 0.0

        for target_n in scales:
            delta = target_n - current_count
            insert_s = 0.0
            if delta > 0:
                logger.info("Inserting %d vectors (target=%d, batch_size=%d)...", delta, target_n, args.batch_size)
                vecs = rng.standard_normal((delta, DIM)).astype(np.float32)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                insert_s = _copy_vectors(raw_conn, vecs, batch_size=args.batch_size)
                cumulative_insert_s += insert_s
                current_count = target_n

            if target_n in done_scales:
                logger.info("Scale N=%d already COMPLETED (vectors retained for next scale).", target_n)
                continue

            try:
                cur = raw_conn.cursor()
                cur.execute("ANALYZE bench_vectors;")
                raw_conn.commit()

                # 1. Exact search (no HNSW index present -> sequential scan)
                exact_plan, _ = _run_explain(cur, q_strs[0], args.top_k)
                t_ex0 = time.perf_counter()
                exact_lat_ms: List[float] = []
                exact_top_k: List[set] = []
                for qs in q_strs:
                    t0 = time.perf_counter()
                    cur.execute(
                        f"SELECT id FROM bench_vectors ORDER BY embedding <=> %s::vector LIMIT {args.top_k};",
                        (qs,),
                    )
                    rows = cur.fetchall()
                    exact_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    exact_top_k.append({r[0] for r in rows})
                exact_total_s = time.perf_counter() - t_ex0

                # 2. Build HNSW index with enlarged maintenance_work_mem
                cur.execute(f"SET LOCAL maintenance_work_mem = %s;", (args.maintenance_work_mem,))
                t_idx0 = time.perf_counter()
                cur.execute(
                    "CREATE INDEX idx_bench_hnsw ON bench_vectors USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);"
                )
                raw_conn.commit()
                idx_build_s = time.perf_counter() - t_idx0

                # 3. HNSW search + EXPLAIN ANALYZE verification
                cur.execute("SET LOCAL enable_seqscan = off;")
                cur.execute(f"SET LOCAL hnsw.ef_search = {int(args.ef_search)};")
                hnsw_plan, _ = _run_explain(cur, q_strs[0], args.top_k)

                t_hn0 = time.perf_counter()
                hnsw_lat_ms: List[float] = []
                recalls: List[float] = []
                precisions: List[float] = []
                for qi, qs in enumerate(q_strs):
                    t0 = time.perf_counter()
                    cur.execute(
                        f"SELECT id FROM bench_vectors ORDER BY embedding <=> %s::vector LIMIT {args.top_k};",
                        (qs,),
                    )
                    rows = cur.fetchall()
                    hnsw_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    got = {r[0] for r in rows}
                    overlap = len(got & exact_top_k[qi])
                    recalls.append(overlap / max(len(exact_top_k[qi]), 1))
                    precisions.append(overlap / float(args.top_k))
                hnsw_total_s = time.perf_counter() - t_hn0
                raw_conn.commit()

                # 4. Storage sizes
                cur.execute(
                    "SELECT pg_relation_size('bench_vectors'), pg_relation_size('idx_bench_hnsw'), "
                    "pg_total_relation_size('bench_vectors'), pg_database_size(current_database());"
                )
                tbl_bytes, idx_bytes, tot_bytes, db_bytes = cur.fetchone()

                # 5. Drop HNSW index before next bulk insert
                cur.execute("DROP INDEX idx_bench_hnsw;")
                raw_conn.commit()
                cur.close()

                ex_stats = latency_stats(exact_lat_ms)
                hn_stats = latency_stats(hnsw_lat_ms)
                mean_recall = float(np.mean(recalls))
                mean_precision = float(np.mean(precisions))
                speedup = ex_stats["avg_ms"] / max(hn_stats["avg_ms"], 1e-6)
                exact_qps = 1000.0 / max(ex_stats["avg_ms"], 1e-6)
                hnsw_qps = 1000.0 / max(hn_stats["avg_ms"], 1e-6)

                scalability_rows.append({
                    "num_vectors": target_n,
                    "insert_time_s": round(insert_s, 3),
                    "cumulative_insert_time_s": round(cumulative_insert_s, 3),
                    "index_build_time_s": round(idx_build_s, 3),
                    "table_size_mb": round(tbl_bytes / (1024 * 1024), 2),
                    "hnsw_index_size_mb": round(idx_bytes / (1024 * 1024), 2),
                    "total_relation_mb": round(tot_bytes / (1024 * 1024), 2),
                    "db_size_mb": round(db_bytes / (1024 * 1024), 2),
                    "exact_avg_ms": round(ex_stats["avg_ms"], 3),
                    "exact_p95_ms": round(_percentile(exact_lat_ms, 95), 3),
                    "exact_p99_ms": round(_percentile(exact_lat_ms, 99), 3),
                    "exact_qps": round(exact_qps, 2),
                    "hnsw_avg_ms": round(hn_stats["avg_ms"], 3),
                    "hnsw_p95_ms": round(_percentile(hnsw_lat_ms, 95), 3),
                    "hnsw_p99_ms": round(_percentile(hnsw_lat_ms, 99), 3),
                    "hnsw_qps": round(hnsw_qps, 2),
                    "hnsw_recall@10_vs_exact": round(mean_recall, 4),
                    "hnsw_precision@10_vs_exact": round(mean_precision, 4),
                    "speedup_x": round(speedup, 2),
                    "exact_plan": exact_plan,
                    "hnsw_plan": hnsw_plan,
                    "status": "COMPLETED",
                })

                exact_vs_hnsw_rows.append({
                    "num_vectors": target_n,
                    "search_mode": "Exact (Sequential Scan)",
                    "avg_latency_ms": round(ex_stats["avg_ms"], 3),
                    "p95_latency_ms": round(_percentile(exact_lat_ms, 95), 3),
                    "p99_latency_ms": round(_percentile(exact_lat_ms, 99), 3),
                    "qps": round(exact_qps, 2),
                    "recall@10_vs_exact": 1.0,
                    "precision@10_vs_exact": 1.0,
                    "plan_node": exact_plan,
                    "status": "COMPLETED",
                })
                exact_vs_hnsw_rows.append({
                    "num_vectors": target_n,
                    "search_mode": f"HNSW (m=16, ef_construction=64, ef_search={args.ef_search})",
                    "avg_latency_ms": round(hn_stats["avg_ms"], 3),
                    "p95_latency_ms": round(_percentile(hnsw_lat_ms, 95), 3),
                    "p99_latency_ms": round(_percentile(hnsw_lat_ms, 99), 3),
                    "qps": round(hnsw_qps, 2),
                    "recall@10_vs_exact": round(mean_recall, 4),
                    "precision@10_vs_exact": round(mean_precision, 4),
                    "plan_node": hnsw_plan,
                    "status": "COMPLETED",
                })

                exec_rows.append({
                    "num_vectors": target_n,
                    "status": "COMPLETED",
                    "insert_time_s": round(insert_s, 3),
                    "index_build_time_s": round(idx_build_s, 3),
                    "exact_total_s": round(exact_total_s, 3),
                    "hnsw_total_s": round(hnsw_total_s, 3),
                    "exact_plan": exact_plan,
                    "hnsw_plan": hnsw_plan,
                    "error": "",
                })

                _write_csv(scalability_csv, scalability_rows)
                _write_csv(exact_vs_hnsw_csv, exact_vs_hnsw_rows)
                _write_csv(exec_log_csv, exec_rows)

                logger.info(
                    "N=%d: insert=%.2fs, build=%.2fs, exact=%.2fms (%.1f QPS), hnsw=%.2fms (%.1f QPS), "
                    "speedup=%.2fx, R@10=%.4f, idx=%.1fMB | plans=(%s | %s)",
                    target_n,
                    insert_s,
                    idx_build_s,
                    ex_stats["avg_ms"],
                    exact_qps,
                    hn_stats["avg_ms"],
                    hnsw_qps,
                    speedup,
                    mean_recall,
                    idx_bytes / (1024 * 1024),
                    exact_plan,
                    hnsw_plan,
                )
            except Exception as exc:
                raw_conn.rollback()
                logger.exception("Scale N=%d failed: %s", target_n, exc)
                exec_rows.append({
                    "num_vectors": target_n,
                    "status": "FAILED",
                    "insert_time_s": round(insert_s, 3),
                    "index_build_time_s": 0.0,
                    "exact_total_s": 0.0,
                    "hnsw_total_s": 0.0,
                    "exact_plan": "",
                    "hnsw_plan": "",
                    "error": str(exc),
                })
                _write_csv(exec_log_csv, exec_rows)

        summary = {
            "hardware": {
                "platform": platform.platform(),
                "cpu_count": os.cpu_count(),
                "postgres_version": pg_ver,
                "pgvector_version": pgv_ver,
            },
            "config": {
                "scales": scales,
                "dim": DIM,
                "num_queries": args.num_queries,
                "top_k": args.top_k,
                "batch_size": args.batch_size,
                "maintenance_work_mem": args.maintenance_work_mem,
                "ef_search": args.ef_search,
                "seed": args.seed,
            },
            "scalability_results": scalability_rows,
            "execution_log": exec_rows,
        }
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved scalability outputs to %s", OUT_DIR)
    finally:
        try:
            cur = raw_conn.cursor()
            cur.execute("DROP TABLE IF EXISTS bench_vectors;")
            raw_conn.commit()
            cur.close()
        except Exception:
            pass
        conn.close()


if __name__ == "__main__":
    main()
