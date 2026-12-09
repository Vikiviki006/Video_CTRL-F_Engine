"""Reproducible experiment configuration manifest for VideoCtrl-F."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


EVAL_SCRIPT_VERSION = "2.0.0"


@dataclass
class ExperimentConfig:
    """Full configuration for one reproducible evaluation run."""

    experiment_name: str
    dataset_path: str
    dataset_version: str = "v1"
    split: str = "all"  # "all", "val", "test"
    video_ids: List[str] = field(default_factory=list)
    query_ids: List[str] = field(default_factory=list)
    model_checkpoint: str = "google/siglip2-so400m-patch14-384"
    embedding_dim: int = 1152
    sampling_strategy: str = "adaptive"
    sampling_threshold: float = 0.08
    min_frame_interval: float = 0.5
    max_frame_interval: float = 3.0
    vector_index_type: str = "hnsw"  # "hnsw" or "exact"
    ef_search: Optional[int] = None
    top_k: int = 10
    candidate_multiplier: int = 3
    graph_depth: int = 2
    max_nodes: int = 40
    max_neighbours_per_node: int = 10
    temporal_group_window: float = 3.0
    ranking_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "vector_weight": 0.65,
            "graph_weight": 0.20,
            "temporal_weight": 0.10,
            "confidence_weight": 0.05,
        }
    )
    eval_script_version: str = EVAL_SCRIPT_VERSION
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )
    experiment_id: str = ""

    def __post_init__(self) -> None:
        if not self.experiment_id:
            payload = json.dumps(asdict(self), sort_keys=True, default=str)
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            self.experiment_id = f"{self.experiment_name}_{ts}_{digest}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

