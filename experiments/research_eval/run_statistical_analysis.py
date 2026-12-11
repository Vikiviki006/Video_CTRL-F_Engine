"""Statistical evaluation (n=23): 95% bootstrap CIs, paired bootstrap CIs, t-test, Wilcoxon, Cohen's d."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
ABLATION_PQ = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "06_Ablation_Study" / "ablation_per_query.csv"
ENCODER_PQ = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "05_Model_Comparison" / "per_query_encoder_comparison.csv"
OUT_DIR = REPO_ROOT / "VideoCtrlF_Research_Outputs" / "09_Statistical_Analysis"

METRICS_IR = ["recall@1", "recall@5", "recall@10", "mrr", "map", "ndcg@10"]
METRICS_ALL = METRICS_IR + ["mean_tiou"]


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_grouped(path: Path, group_col: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    data: Dict[str, Dict[str, Dict[str, float]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            g = row[group_col]
            qid = row["query_id"]
            vals: Dict[str, float] = {}
            for m in METRICS_ALL:
                if m in row and row[m] != "":
                    vals[m] = float(row[m])
            data.setdefault(g, {})[qid] = vals
    return data


def _bootstrap_ci(arr: np.ndarray, n_boot: int = 10000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_tests(base: np.ndarray, enh: np.ndarray) -> Dict[str, float]:
    diff = enh - base
    mean_diff = float(np.mean(diff))
    lo, hi = _bootstrap_ci(diff)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    if np.allclose(diff, 0.0):
        return {
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ttest_p": 1.0,
            "wilcoxon_p": 1.0,
            "cohens_d": 0.0,
        }
    _, t_p = stats.ttest_rel(enh, base)
    try:
        _, w_p = stats.wilcoxon(enh, base, zero_method="wilcox")
    except ValueError:
        w_p = 1.0
    d = mean_diff / sd if sd > 1e-12 else 0.0
    return {
        "mean_diff": mean_diff,
        "ci95_low": lo,
        "ci95_high": hi,
        "ttest_p": float(t_p) if not np.isnan(t_p) else 1.0,
        "wilcoxon_p": float(w_p) if not np.isnan(w_p) else 1.0,
        "cohens_d": float(d),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ablation = _load_grouped(ABLATION_PQ, "stage")
    encoders = _load_grouped(ENCODER_PQ, "model_name")

    ci_rows: List[Dict[str, Any]] = []
    for source_name, groups, metrics in [
        ("Ablation", ablation, METRICS_ALL),
        ("Encoder", encoders, METRICS_IR),
    ]:
        for gname, qmap in groups.items():
            qids = sorted(qmap.keys())
            for m in metrics:
                arr = np.array([qmap[q][m] for q in qids], dtype=np.float64)
                lo, hi = _bootstrap_ci(arr)
                ci_rows.append({
                    "group": source_name,
                    "method": gname,
                    "metric": m,
                    "n": len(arr),
                    "mean": round(float(np.mean(arr)), 4),
                    "std": round(float(np.std(arr, ddof=1)), 4),
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                })

    _write_csv(OUT_DIR / "confidence_intervals.csv", ci_rows)

    sig_rows: List[Dict[str, Any]] = []
    comparisons = []
    if "A" in ablation and "E" in ablation:
        comparisons.append(("Ablation: Stage E vs Stage A", ablation["A"], ablation["E"], METRICS_ALL))
    if "B" in ablation and "E" in ablation:
        comparisons.append(("Ablation: Stage E vs Stage B", ablation["B"], ablation["E"], METRICS_ALL))
    if "D" in ablation and "E" in ablation:
        comparisons.append(("Ablation: Stage E vs Stage D", ablation["D"], ablation["E"], METRICS_ALL))
    if "openai/clip-vit-large-patch14" in encoders and "google/siglip2-so400m-patch14-384" in encoders:
        comparisons.append(("Encoder: SigLIP-2 vs CLIP-L/14", encoders["openai/clip-vit-large-patch14"], encoders["google/siglip2-so400m-patch14-384"], METRICS_IR))
    if "google/siglip-so400m-patch14-384" in encoders and "google/siglip2-so400m-patch14-384" in encoders:
        comparisons.append(("Encoder: SigLIP-2 vs SigLIP-1", encoders["google/siglip-so400m-patch14-384"], encoders["google/siglip2-so400m-patch14-384"], METRICS_IR))
    for label, base_map, enh_map, metrics in comparisons:
        qids = sorted(set(base_map.keys()) & set(enh_map.keys()))
        if not qids:
            continue
        for m in metrics:
            b_arr = np.array([base_map[q][m] for q in qids], dtype=np.float64)
            e_arr = np.array([enh_map[q][m] for q in qids], dtype=np.float64)
            res = _paired_tests(b_arr, e_arr)
            sig_rows.append({
                "comparison": label,
                "metric": m,
                "n": len(qids),
                "mean_baseline": round(float(np.mean(b_arr)), 4),
                "mean_enhanced": round(float(np.mean(e_arr)), 4),
                "mean_diff": round(res["mean_diff"], 4),
                "paired_boot_ci95_low": round(res["ci95_low"], 4),
                "paired_boot_ci95_high": round(res["ci95_high"], 4),
                "ttest_p_value": round(res["ttest_p"], 6),
                "wilcoxon_p_value": round(res["wilcoxon_p"], 6),
                "cohens_d": round(res["cohens_d"], 4),
                "significant_p05": res["ttest_p"] < 0.05 or res["wilcoxon_p"] < 0.05,
            })

    _write_csv(OUT_DIR / "significance_tests.csv", sig_rows)
    print(f"Saved statistical analysis outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
