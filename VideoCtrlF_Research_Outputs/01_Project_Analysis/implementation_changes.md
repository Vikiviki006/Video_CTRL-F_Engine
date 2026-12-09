# Planned Implementation Changes & Preservation Strategy

## 1. Preserved Components (Unchanged Core Contracts)
- `backend/app/services/search_service.py`: Preserved as the frozen vector-only baseline (`_temporal_group` and `search`).
- `backend/app/services/model_service.py`: Preserved SigLIP-2 singleton, L2 normalization, and `max_length` text padding.
- `backend/app/services/graph_service.py`: Preserved `build_graph_for_video` and bounded `expand_from_seeds` BFS traversal.
- `experiments/evaluation/metrics.py` & `temporal_metrics.py`: Preserved IR and tIoU metric definitions.

## 2. Targeted Enhancements
1. **Dynamic Adaptive Keyframe Extraction (`backend/app/services/embedding_service.py`)**:
   - Preserve `extract_adaptive_keyframes()` with default fixed threshold `0.08` as baseline.
   - Add `extract_keyframes_with_method()` supporting:
     - `fixed_threshold` (configurable `threshold` in `{0.04, 0.06, 0.08, 0.10, 0.12}`)
     - `dynamic_mad` (Rolling Median $M(t)$ + MAD(t) over window $W$, $\text{Threshold}(t) = \text{clip}(M(t) + \lambda \cdot 1.4826 \cdot \text{MAD}(t), \tau_{\min}, \tau_{\max})$)
     - `fixed_interval` (fixed-rate sampling every `0.5s` or `1.0s`)
2. **Graph Reranking Calibration (`backend/app/services/graph_ranking_service.py`)**:
   - Add candidate-pool min-max normalization option for `vector_score` (and depth-decay weighting for expanded nodes) so `graph_score` complements rather than overwhelms SigLIP-2 cosine similarity.
   - Keep raw `vector_score` available and preserve `RankingConfig` compatibility.
3. **Temporal Interval Grouping (`experiments/evaluation/temporal_metrics.py` & evaluation runner)**:
   - Group retrieved frames per video into contiguous temporal intervals `[segment_start, segment_end]` using `TEMPORAL_GROUP_WINDOW` and evaluate `Mean tIoU`, `Recall@IoU 0.3`, `0.5`, and `0.7`.
4. **Reproducible Experiment & Analysis Suite (`experiments/research_eval/`)**:
   - Implement modular scripts for:
     - Dataset manifest & statistics
     - Baseline & keyframe extraction sweep
     - Graph depth sweep (D0–D3) & reranking comparison
     - Multi-model comparison (CLIP, SigLIP, SigLIP-2)
     - Temporal localization & 5-stage ablation (A–E)
     - PostgreSQL/pgvector Exact vs. HNSW & scalability benchmark (1k–100k vectors)
     - Paired statistical significance & confidence intervals
     - Visualization & `.docx` report generation
