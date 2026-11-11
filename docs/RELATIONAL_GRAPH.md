# How the relational graph works

This document explains the graph layer end to end: what a node and an edge
mean, how a video's graph is built, how a search traverses it, and how the
traversal changes the final ranking. It describes the code in
`backend/app/services/graph_service.py`,
`backend/app/services/graph_ranking_service.py` and
`backend/app/services/graph_search_service.py`.

> **Scope.** The graph is a _relational projection_ stored in the same
> PostgreSQL database as the pgvector index. There is no Neo4j and no graph
> engine. Every edge carries a `basis` recording why it exists.

---

## 1. Why a graph at all?

Plain vector search answers one question: _which stored frame is closest to the
text query?_ It has three weaknesses the graph addresses:

| Weakness                              | Graph response                                                      |
| ------------------------------------- | ------------------------------------------------------------------- |
| A frame is scored in isolation        | `SIMILAR_TO` edges connect frames with measured visual similarity   |
| Near-duplicates crowd the top-K       | scene and temporal context let re-ranking prefer distinct moments   |
| A cosine number is not an explanation | every result carries the traversed nodes and edges that produced it |

The graph does **not** replace the vector index. It re-ranks a candidate pool
that pgvector already produced, so the baseline and the graph path remain
comparable.

---

## 2. The schema

```mermaid
graph TD
    V[VIDEO] -->|CONTAINS| S[SCENE]
    S -->|CONTAINS| F[FRAME]
    F -->|BELONGS_TO| S
    F -->|FOLLOWED_BY| F2[FRAME next]
    F2 -->|PRECEDES| F
    F -.->|SIMILAR_TO measured cosine| F3[FRAME similar]
    F -.->|DEPICTS only with a real extractor| C[OBJECT / TEXT / CONCEPT]
```

```
videos
  └── video_frames                     (retained keyframes + vector(1152))
        └── graph_nodes                (VIDEO, SCENE, FRAME per retained keyframe)
              └── graph_edges          (CONTAINS, BELONGS_TO, FOLLOWED_BY,
                                        PRECEDES, SIMILAR_TO, ...)
```

```
VIDEO ──CONTAINS──► SCENE ──CONTAINS──► FRAME
  ▲                   ▲                   │
  │                   └────BELONGS_TO─────┘
  │                                       │
  └── (root only)                         ├── FOLLOWED_BY ──► next FRAME
                                          ├── PRECEDES    ──► previous FRAME
                                          └── SIMILAR_TO  ──► visually similar FRAME
FRAME ──DEPICTS──► OBJECT / TEXT / CONCEPT   (only with a real extractor)
```

### Tables

| Table         | Key columns                                                                                                   | Purpose                             |
| ------------- | ------------------------------------------------------------------------------------------------------------- | ----------------------------------- |
| `graph_nodes` | `id`, `video_id`, `node_type`, `entity_key`, `frame_id`, `timestamp_start/end`, `confidence`, `metadata`      | one addressable entity              |
| `graph_edges` | `source_node_id`, `target_node_id`, `relationship`, `weight`, `confidence`, `timestamp_start/end`, `metadata` | one directed, weighted relationship |

Important constraints:

- `UNIQUE (video_id, node_type, entity_key)` makes node creation idempotent, so
  rebuilding a video converges instead of duplicating rows.
- `UNIQUE (source_node_id, target_node_id, relationship)` does the same for
  edges.
- `ON DELETE CASCADE` runs `videos → video_frames → graph_nodes →
graph_edges`. Orphaned edges are impossible by schema, not convention.
- `CHECK` constraints enforce the node/relationship vocabularies and require
  `weight`, `confidence` in `[0, 1]`.
- `source_node_id <> target_node_id`: no self-loops.

### Node types

| Type                        | Written by the shipped pipeline? | Meaning                                                             |
| --------------------------- | -------------------------------- | ------------------------------------------------------------------- |
| `VIDEO`                     | yes                              | exactly one root node per video                                     |
| `SCENE`                     | yes                              | a cluster of retained keyframes within `GRAPH_SCENE_WINDOW_SECONDS` |
| `FRAME`                     | yes                              | one node per retained keyframe, with a real `frame_id` FK           |
| `OBJECT`, `TEXT`, `CONCEPT` | **no**                           | reserved for a real detector/OCR/captioner                          |

The shipped configuration has **no concept layer**. `graph_extraction_service`
defines the `GraphExtractor` protocol and ships `NullGraphExtractor`, which
returns `[]`. No `DEPICTS` edge is ever invented.

### Edge types

| Relationship                                               | Direction                    | Basis (`metadata.basis`)     | Measured from     |
| ---------------------------------------------------------- | ---------------------------- | ---------------------------- | ----------------- |
| `CONTAINS`                                                 | video → scene, scene → frame | `deterministic_containment`  | node construction |
| `BELONGS_TO`                                               | frame → scene                | `deterministic_containment`  | node construction |
| `FOLLOWED_BY`                                              | frame → next frame           | `timestamp_ordering`         | real timestamps   |
| `PRECEDES`                                                 | frame → previous frame       | `timestamp_ordering`         | real timestamps   |
| `SIMILAR_TO`                                               | frame ↔ frame                | `measured_cosine_similarity` | stored embeddings |
| `DEPICTS`                                                  | frame → object/text/concept  | `extractor:<name>`           | a real extractor  |
| `RELATED_TO`, `SUPPORTS`, `ASSOCIATED_WITH`, `OCCURS_NEAR` | any                          | extractor-dependent          | not written today |

`weight` is the strength of the relation. For `SIMILAR_TO` it is the **measured
cosine similarity** stored verbatim. `confidence` is how much the producing
stage trusted the evidence; deterministic nodes use `1.0`.

---

## 3. How a video's graph is built

Construction runs **after** keyframes and embeddings are committed, inside the
background indexing task (`video_service.process_video_background`), and writes
the whole graph in one transaction. It never commits by itself: the caller
owns the transaction, so a failure rolls back and the video is marked `failed`.

```
load retained frames (id, timestamp, frame_number, embedding)
        │
        ▼
1. VIDEO node                       entity_key = "video"
        │
        ▼
2. FRAME node per retained frame    entity_key = "frame:<uuid>"
        │
        ▼
3. SCENE nodes                      cluster timestamps where gap <= scene window
        │
        ▼
4. structural edges                 VIDEO→SCENE, SCENE→FRAME, FRAME→SCENE
        │
        ▼
5. temporal edges                   consecutive frames: FOLLOWED_BY + PRECEDES
        │
        ▼
6. similarity edges                 cosine matrix → top-k per frame
                                    keep pairs with cosine >= threshold
        │
        ▼
7. extractor output                 none with NullGraphExtractor
```

### 3.1 Scene clustering

Given retained timestamps in ascending order, a new scene starts whenever the
gap to the previous retained frame exceeds `GRAPH_SCENE_WINDOW_SECONDS`
(default `3.0`). This is a single-linkage sweep over real timestamps — no
model and no guessed threshold.

```
timestamps: 0.0  0.9  1.8  2.7  6.1  7.0  12.4
gaps:           0.9  0.9  0.9  3.4  0.9  5.4
scenes:     [ 0.0–2.7 ]      [ 6.1–7.0 ]   [ 12.4 ]
```

### 3.2 Similarity edges

For `n` retained frames the builder computes an `n × n` cosine matrix. For each
frame it keeps the top `GRAPH_SIMILAR_TOP_K` (default `5`) neighbours, then
writes an undirected pair once (`i < j`) if the measured cosine is at least
`GRAPH_SIMILARITY_THRESHOLD` (default `0.80`). The edge `weight` is that cosine
value, and `metadata` records the similarity and threshold.

`GRAPH_MAX_EDGES_PER_VIDEO` (default `20 000`) is a hard budget. Structural and
temporal edges are always written; semantic edges stop when the budget is
exhausted and `edges_truncated` is recorded. Truncation is deterministic
(highest similarity first).

### 3.3 What is guaranteed

- Every edge has a basis in its metadata.
- No random or guessed edge values.
- No partial graph on failure: one transaction.
- Rebuilding is idempotent (unique keys).

---

## 4. How a graph search traverses it

`POST /api/v1/search/graph` runs four timed stages:

```
query text
   │  SigLIP-2 text encoder
   ▼
query embedding (1152-d, L2-normalised)
   │  same pgvector SQL as /search, LIMIT = top_k × GRAPH_CANDIDATE_MULTIPLIER
   ▼
candidate frames (seeds)
   │  bounded BFS from the seed FRAME nodes
   ▼
expanded nodes + traversed edges (each node gets a depth and a reached_by chain)
   │  four-term re-ranking
   ▼
ranked results + score breakdown + evidence
```

### 4.1 Matched seeds

The candidates are the same frames the vector baseline returns, only with a
larger pool. Their `graph_nodes.frame_id` values are the seed set `S`.

### 4.2 Bounded BFS

`expand_from_seeds` is breadth-first over **level-sized batches**, not per-node
queries:

```
level 0:  SELECT nodes WHERE frame_id IN (seed frame ids)          -- 1 query
level d:  SELECT edges touching the current frontier               -- 1 query
          SELECT the newly discovered nodes                        -- 1 query
stop at max_depth AND max_nodes
```

So a search costs `1 + 2 × depth` round-trips regardless of graph size. There
is no N+1. Both caps are hard:

- `graph_depth` is clamped to `GRAPH_MAX_DEPTH` (default `2`).
- `max_nodes` is `GRAPH_MAX_NODES` (default `200`).

`graph_depth = 0` performs no expansion and therefore reproduces the
vector-only ordering — it is condition A of the ablation, reached through the
same code path rather than a second implementation.

The traversal records, for every reached node, a `reached_by` evidence chain:
which edge, from which node, at which depth. That is what the API returns as
`related_nodes` and `relationships`.

### 4.3 What the response contains

| Field              | Meaning                                       |
| ------------------ | --------------------------------------------- |
| `vector_score`     | `clip01(1 − cosine_distance)` from pgvector   |
| `graph_score`      | four-term graph sub-score (below)             |
| `temporal_score`   | density of the result in the timeline         |
| `confidence_score` | geometric mean of node confidences            |
| `final_score`      | weighted combination of the four              |
| `contributions`    | additive breakdown that sums to `final_score` |
| `related_nodes`    | nodes reached by traversal                    |
| `relationships`    | traversed edges, each with `basis`            |
| `graph_available`  | false when depth 0 / graph empty / disabled   |
| `stage_latency_ms` | embedding, retrieval, expansion, re-ranking   |

---

## 5. The scoring formula

```
FinalScore = ( α·VectorScore + β·GraphScore + γ·TemporalScore + δ·ConfidenceScore )
             ─────────────────────────────────────────────────────────────────────
                                  α + β + γ + δ

GraphScore = ( a_d·DirectSimilarity + a_s·SceneOverlap
             + a_c·EdgeConfidence  + a_t·TemporalAdjacency )
             ─────────────────────────────────────────────────
                            a_d + a_s + a_c + a_t
```

| Weight | Setting                 | Default |
| ------ | ----------------------- | ------- |
| α      | `VECTOR_WEIGHT`         | 0.65    |
| β      | `GRAPH_WEIGHT`          | 0.20    |
| γ      | `TEMPORAL_WEIGHT`       | 0.10    |
| δ      | `CONFIDENCE_WEIGHT`     | 0.05    |
| a_d    | `GRAPH_DIRECT_COEFF`    | 0.40    |
| a_s    | `GRAPH_SCENE_COEFF`     | 0.25    |
| a_c    | `GRAPH_EDGE_CONF_COEFF` | 0.20    |
| a_t    | `GRAPH_TEMPORAL_COEFF`  | 0.15    |

Weights are normalised by their sum, so any non-negative set keeps the score in
`[0, 1]`.

### 5.1 Term by term

**VectorScore**

```
VectorScore = clip01(1 − cosine_distance(query, frame))
```

Read from pgvector's `<=>` operator. Identical to the baseline, not
renormalised, so the two paths stay comparable. Negative cosines contribute 0.

**DirectSimilarity**

```
max over SIMILAR_TO edges (F ↔ G), G ∈ seeds, of edge.weight      (0 if none)
```

Answers: _does this frame look like something the query already matched?_ The
weight is measured, so this term cannot exceed its evidence.

**SceneOverlap**

```
min(1, |SCENE(F) ∩ SCENE(seeds)| / max(1, |SCENE(seeds)|))
```

Answers: _is this frame inside a shot that a seed is also inside?_

**EdgeConfidence**

```
mean(edge.confidence for each traversed edge that reached F)     (0 for a depth-0 seed)
```

**TemporalAdjacency**

```
max over temporal edges (F ↔ G), G ∈ seeds, of
    1 / (1 + |t(F) − t(G)| / TEMPORAL_WINDOW_SECONDS)             (0 if none)
```

Monotone decreasing in the gap: 1 at zero gap, 0.5 at exactly one window. It is
a chosen convention, not a fitted value.

**TemporalScore**

```
max(0, 1 − min_{r' ≠ r} |t(r) − t(r')| / TEMPORAL_WINDOW_SECONDS)
= 0 when r is the only candidate
```

Rewards a contiguous run of results over an isolated spike. `r' ≠ r` is
important: including the candidate itself would make the term a constant.

**ConfidenceScore**

Geometric mean of `node.confidence` over the result and its related nodes.
Geometric, so one unconfident node drags the score down.

> **Honest limitation.** With `NullGraphExtractor`, every node is built
> deterministically with `confidence = 1.0`, so this term is **identically 1.0
> and ranking-neutral** in the shipped configuration. The ablation sets
> `CONFIDENCE_WEIGHT = 0` for that reason. It becomes meaningful only when a
> real extractor is registered.

### 5.2 Tie-breaking

```
key = (−final_score, −vector_score, timestamp_seconds, frame_id)
```

Total and deterministic. Two runs over the same data produce identical
orderings.

---

## 6. Worked example

A frame at `t = 42.5 s` that pgvector ranked third for _"speaker drawing a
diagram on a whiteboard"_:

```
Seed (vector candidate)              FRAME @ 42.5s
   │
   ├── SIMILAR_TO ───────────────►  FRAME @ 44.1s   weight 0.91
   │                                basis: measured_cosine_similarity
   ├── BELONGS_TO ───────────────►  SCENE 41.0–45.2s
   │                                basis: deterministic_containment
   ├── FOLLOWED_BY ──────────────►  FRAME @ 44.1s   gap 1.6s
   │                                basis: timestamp_ordering
   └── PRECEDES ◄─────────────────  FRAME @ 40.2s   gap 2.3s
                                    basis: timestamp_ordering
```

The API returns exactly this as `related_nodes` + `relationships`, and the
Streamlit "Why this result?" expander renders it. A `DEPICTS → CONCEPT
"whiteboard"` edge would appear **only** with a real extractor registered.

---

## 7. Configuration

| Variable                     | Default | Role                                                       |
| ---------------------------- | ------- | ---------------------------------------------------------- |
| `GRAPH_ENABLED`              | `true`  | master switch; `false` writes no graph rows                |
| `GRAPH_EXTRACTOR`            | `null`  | only `null` is registered; unknown values are a hard error |
| `GRAPH_MAX_DEPTH`            | `2`     | hard hop cap                                               |
| `GRAPH_MAX_NODES`            | `200`   | hard node cap                                              |
| `GRAPH_SIMILARITY_THRESHOLD` | `0.80`  | minimum measured cosine for `SIMILAR_TO`                   |
| `GRAPH_SIMILAR_TOP_K`        | `5`     | max similarity neighbours per frame                        |
| `GRAPH_MAX_EDGES_PER_VIDEO`  | `20000` | edge budget; truncation is logged                          |
| `GRAPH_SCENE_WINDOW_SECONDS` | `3.0`   | scene clustering gap                                       |
| `TEMPORAL_WINDOW_SECONDS`    | `5.0`   | temporal scoring scale                                     |
| `GRAPH_CANDIDATE_MULTIPLIER` | `3`     | candidate pool = `top_k × this`                            |

All values live in `backend/app/core/config.py` and are read from `.env`.

---

## 8. How to inspect a real graph

### Through the API

```bash
curl http://localhost:8000/api/v1/videos/<video-id>/graph
```

### Through the Streamlit UI

Open **Graph explorer**, choose a video, and filter node types /
relationships. Frames sit on the time axis, scenes one row above, and the video
root at the top.

### Through SQL (Supabase or local)

```sql
-- size of each graph
SELECT v.original_filename,
       count(DISTINCT n.id) AS nodes,
       count(DISTINCT e.id) AS edges
FROM videos v
LEFT JOIN graph_nodes n ON n.video_id = v.id
LEFT JOIN graph_edges e ON e.source_node_id = n.id OR e.target_node_id = n.id
GROUP BY v.id, v.original_filename;

-- every edge type and its basis
SELECT relationship,
       metadata->>'basis' AS basis,
       count(*)
FROM graph_edges
GROUP BY relationship, metadata->>'basis'
ORDER BY relationship;

-- strongest measured similarity edges
SELECT weight, source_node_id, target_node_id
FROM graph_edges
WHERE relationship = 'SIMILAR_TO'
ORDER BY weight DESC
LIMIT 20;
```

---

## 9. Limitations (stated, not hidden)

1. **No concept layer.** No detector, OCR, ASR or captioner. `DEPICTS` is
   never written; the graph is structural + temporal + similarity only.
2. **`ConfidenceScore` is ranking-neutral** in the shipped configuration.
3. **Weights are defaults, not tuned.** They are engineering choices.
4. **Scene clustering is a time-gap heuristic**, not shot-boundary detection.
5. **No temporal edge across non-consecutive frames.** `FOLLOWED_BY` connects
   adjacent retained keyframes only; `OCCURS_NEAR` is reserved.
6. **One video's graph is independent.** There are no cross-video edges.

These limits are why the evaluation harness reports `N/A` rather than a
plausible-looking improvement until real measurements exist.
