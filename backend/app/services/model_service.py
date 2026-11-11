
import os
import threading
from typing import List, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel

from app.core.config import get_settings
from app.core.logging import setup_logging

logger = setup_logging()
settings = get_settings()

# The database schema stores vector(1152).
EXPECTED_EMBEDDING_DIM = 1152


def _as_embedding_tensor(output):
    """Return the embedding tensor from get_*_features."""
    if isinstance(output, torch.Tensor):
        return output

    pooler = getattr(output, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler

    raise TypeError(
        "Unexpected return type from SigLIP get_*_features: "
        f"{type(output).__name__}. Expected a torch.Tensor or an object "
        "with a pooler_output tensor."
    )


def _configured_dimension(config) -> int:
    """Best-effort read of the checkpoint's joint embedding width."""
    text_config = getattr(config, "text_config", None)

    for source in (text_config, config):
        if source is None:
            continue

        for attribute in ("projection_size", "hidden_size"):
            value = getattr(source, attribute, None)

            if isinstance(value, int) and value > 0:
                return value

    return 0


class ModelService:
    """Singleton SigLIP-2 model service. Loaded once and reused."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False

        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        hf_home = os.environ.get("HF_HOME") or str(
            settings.hf_home_path
        )

        logger.info(
            f"Loading SigLIP-2 model '{settings.MODEL_NAME}' "
            f"on {self.device} (HF_HOME={hf_home})"
        )

        if not os.path.isdir(hf_home):
            logger.warning(
                "HF_HOME does not exist yet; the first run will "
                "download the checkpoint (~4.5 GB). Set HF_HOME "
                "in .env to a persistent directory with enough "
                "free disk space."
            )

        self.processor = AutoProcessor.from_pretrained(
            settings.MODEL_NAME
        )

        self.model = AutoModel.from_pretrained(
            settings.MODEL_NAME
        ).to(self.device)

        self.model.eval()

        dimension = _configured_dimension(self.model.config)

        self.embedding_dim = (
            dimension or EXPECTED_EMBEDDING_DIM
        )

        if dimension and dimension != EXPECTED_EMBEDDING_DIM:
            raise RuntimeError(
                f"MODEL_NAME='{settings.MODEL_NAME}' produces "
                f"{dimension}-dim embeddings, but "
                f"video_frames.embedding is "
                f"vector({EXPECTED_EMBEDDING_DIM}). "
                "Use google/siglip2-so400m-patch14-384 "
                "or change the schema deliberately; "
                "the model is not being switched silently."
            )

        self._initialized = True

        logger.info(
            f"SigLIP-2 model loaded successfully | "
            f"dim={self.embedding_dim} | device={self.device}"
        )

    def _text_padding_kwargs(self) -> dict:
        """Return the correct padding configuration for the checkpoint."""

        text_config = getattr(
            self.model.config, "text_config", None
        )

        max_length = getattr(
            text_config, "max_position_embeddings", None
        )

        if not max_length:
            max_length = getattr(
                self.model.config,
                "max_position_embeddings",
                None
            )

        if not max_length:
            max_length = getattr(
                self.processor.tokenizer,
                "model_max_length",
                None
            )

        if not max_length or max_length > 10000:
            return {"padding": True}

        return {
            "padding": "max_length",
            "max_length": int(max_length)
        }

    def _check_dimension(
        self,
        array: np.ndarray,
        kind: str
    ) -> np.ndarray:
        """Validate embedding dimensions before database insertion."""

        if (
            array.ndim != 2
            or array.shape[1] != EXPECTED_EMBEDDING_DIM
        ):
            raise RuntimeError(
                f"SigLIP-2 {kind} embeddings have shape "
                f"{getattr(array, 'shape', None)}; "
                f"expected (batch, {EXPECTED_EMBEDDING_DIM}). "
                "Refusing to insert an incompatible vector."
            )

        return array

    def encode_images(
        self,
        images: List[Image.Image]
    ) -> np.ndarray:
        """Encode PIL images into L2-normalized embeddings."""

        if not images:
            return np.empty(
                (0, EXPECTED_EMBEDDING_DIM),
                dtype=np.float32
            )

        inputs = self.processor(
            images=images,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():
            emb = _as_embedding_tensor(
                self.model.get_image_features(**inputs)
            )

            emb = torch.nn.functional.normalize(
                emb,
                p=2,
                dim=-1
            )

        return self._check_dimension(
            emb.cpu().numpy(),
            "image"
        )

    def encode_text(
        self,
        texts: Union[str, List[str]]
    ) -> np.ndarray:
        """Encode text queries into L2-normalized embeddings."""

        if isinstance(texts, str):
            texts = [texts]

        inputs = self.processor(
            text=texts,
            return_tensors="pt",
            **self._text_padding_kwargs()
        ).to(self.device)

        with torch.inference_mode():
            emb = _as_embedding_tensor(
                self.model.get_text_features(**inputs)
            )

            emb = torch.nn.functional.normalize(
                emb,
                p=2,
                dim=-1
            )

        return self._check_dimension(
            emb.cpu().numpy(),
            "text"
        )


# Global singleton instance (lazy initialization)
_model_service: ModelService | None = None
_init_lock = threading.Lock()


def get_model_service() -> ModelService:
    """Return the process-wide model, loading it once under a lock."""

    global _model_service

    if _model_service is None:
        with _init_lock:
            if _model_service is None:
                _model_service = ModelService()

    return _model_service
