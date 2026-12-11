## Enh 3: run_model_comparison.py (PARTIAL / BLOCKED for SigLIP & SigLIP2)
- `openai/clip-vit-large-patch14` completed on CPU (261 keyframes, 23 queries) and saved to `05_Model_Comparison/encoder_comparison.csv`.
- `google/siglip-so400m-patch14-384` timed out (>300s on CPU) on full workload (261 keyframes) and on reduced workload (`--limit-videos 2`, 82 keyframes). Killed per 5-minute timeout rule; `baseline_comparison.csv` generated with CLIP results and BLOCKED/PENDING entries.

## Enh 6: run_scalability_benchmark.py (REDUCED / PARTIAL)
- Completed and saved scales `1000, 5000, 10000` in `08_Scalability/scalability_results.csv` and `08_Scalability/exact_vs_hnsw.csv`.
- `50000` scale timed out (>300s); retry with `--scales 1000,5000,10000,25000` also timed out (>300s). Kept partial CSVs for 1k/5k/10k.
