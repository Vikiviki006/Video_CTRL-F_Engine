# Existing Implementation Analysis

## 1. Component-by-Component Inventory

| Component | Source File(s) | Current Parameter Values | Status |
|---|---|---|---|
| **Keyframe Extraction** | `backend/app/services/embedding_service.py` (`extract_adaptive_keyframes`) | `FRAME_DIFF_THRESHOLD=0.08`, `MIN_FRAME_INTERVAL_SECONDS=0.5`, `MAX_FRAME_INTERVAL_SECONDS=3.0`, 64x36 grayscale resize | Working (fixed threshold only) |
| **SigLIP-2 Encoder** | `backend/app/services/model_service.py` (`ModelService`) | `MODEL_NAME=google/siglip2-so400m-patch14-384`, dim=1152, L2-normalized, `max_length` padding | Working |
| **PostgreSQL + pgvector** | `backend/app/db/init.sql`, `session.py`, `vector.py` | `vector(1152)`, `vector_cosine_ops` HNSW index, `CAST(:emb AS vector)` | Working (requires live DB) |
| **Vector Search (Baseline)** | `backend/app/services/search_service.py` | `TEMPORAL_GROUP_WINDOW=3.0`, over-fetch `top_k * 3` | Working (frozen baseline) |
| **Graph Construction** | `backend/app/services/graph_service.py` (`build_graph_for_video`) | `GRAPH_SCENE_WINDOW_SECONDS=3.0`, `GRAPH_SIMILARITY_THRESHOLD=0.80`, `GRAPH_SIMILAR_TOP_K=5`, `GRAPH_MAX_EDGES_PER_VIDEO=20000` | Working |
| **Graph Traversal** | `backend/app/services/graph_service.py` (`expand_from_seeds`) | `GRAPH_MAX_DEPTH=2`, `GRAPH_MAX_NODES=200`, `max_neighbours_per_node=20` | Working |
| **Graph Reranking** | `backend/app/services/graph_ranking_service.py` (`rank_candidates`) | `VECTOR_WEIGHT=0.65`, `GRAPH_WEIGHT=0.20`, `TEMPORAL_WEIGHT=0.10`, `CONFIDENCE_WEIGHT=0.05`; `a_d=0.40, a_s=0.25, a_c=0.20, a_t=0.15` | **Needs improvement** (unnormalized score scale mismatch) |
| **Temporal Localization** | `experiments/evaluation/temporal_metrics.py`, `search_service.py` | `DEFAULT_CLIP_HALF_WIDTH=2.5` (5s clip), `TEMPORAL_GROUP_WINDOW=3.0` | **Needs improvement** (search results lack explicit `[segment_start, segment_end]` intervals) |
| **Evaluation Harness** | `experiments/evaluation/evaluate_per_video.py`, `evaluate_retrieval.py`, `metrics.py` | Top-K=20, Recall/Precision/nDCG/HitRate/MRR/MAP | Working |
| **Dataset** | `experiments/datasets/videos/` + `evaluation_7videos.annotations.json` | 7 videos (~30–40s each), 23 human-annotated queries | Working |

## 2. Identified Limitations in Existing Code

1. **Keyframe Extraction (`embedding_service.py`)**:
   - Uses a single static threshold (`0.08`). Videos with low-motion scenes or fast-cut transitions cannot adapt dynamically to local visual-change statistics.
   - No built-in support for comparing fixed-threshold, dynamic Median-MAD threshold, and fixed-rate sampling in a unified parameterized interface.
2. **Score Scale Mismatch in Graph Reranking (`graph_ranking_service.py`)**:
   - SigLIP-2 raw cosine similarities (`vector_score`) typically lie in `[0.05, 0.25]`, whereas `graph_score` lies in `[0.40, 0.95]` and `temporal_score` in `[0.0, 1.0]`.
   - Direct linear combination (`0.65 * v + 0.20 * g + 0.15 * t`) causes `graph_score` to overpower `vector_score`, degrading Recall@10 from `0.6862` (Condition A) to `0.6189` (Condition D) in prior 7-video logs.
3. **Temporal Grouping & Interval Output (`search_service.py`, `graph_search_service.py`)**:
   - `_temporal_group` in `search_service.py` returns only the single best frame per cluster without emitting `segment_start` / `segment_end` interval boundaries.
   - `graph_search_service.py` does not group or emit predicted temporal intervals for tIoU evaluation.
4. **Missing Experimental Modules**:
   - No multi-backbone comparison runner (CLIP vs. SigLIP vs. SigLIP-2) in `experiments/evaluation/` (referenced in `AGENT.md` but absent from disk).
   - No pgvector exact vs. HNSW scalability benchmark script.
   - No statistical significance testing (paired bootstrap CIs, Wilcoxon signed-rank / paired t-test, effect size).
5. **Pre-existing Test Bug**:
   - `backend/tests/test_graph_depth_and_ranking_fixes.py::test_rank_candidates_promotes_expanded_frames_and_respects_cap` fails with `TypeError: make_node() got an unexpected keyword argument 'timestamp_start'`.
6. **Environment State**:
   - No `.env` file present; local PostgreSQL 18 + pgvector is installed on disk (`C:\Program Files\PostgreSQL\18`) but not initialized/running; PyTorch in `.venv` is CPU-only (`2.15.0+cpu`).
