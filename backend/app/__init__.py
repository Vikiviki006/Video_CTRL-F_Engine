# VideoCtrl-F Backend Application

import os
from pathlib import Path

# huggingface_hub resolves HF_HOME / HF_HUB_CACHE once, at import time, which
# happens long before pydantic builds Settings. Exporting them here - before
# anything imports transformers - is what makes the HF_HOME from .env actually
# take effect. Without it the model cache silently falls back to
# ~/.cache/huggingface, which is fatal on a machine whose system drive is full.
#
# The repository root is derived from __file__, not the current directory, so
# the same cache is used whether uvicorn starts in the repo root, in backend/ or
# anywhere else. Relative HF paths are resolved against the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_FILE = _REPO_ROOT / ".env"

_HF_ENV_KEYS = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "HF_HUB_DISABLE_XET",
    "HF_TOKEN",
)
_PATH_KEYS = {"HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"}


def _export_hf_env() -> None:
    """Copy HF_* settings from the repository-root .env into ``os.environ``.

    Real environment variables win over the file (setdefault), and relative
    cache paths are made absolute against the repository root.
    """
    if _ENV_FILE.is_file():
        try:
            lines = _ENV_FILE.read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key not in _HF_ENV_KEYS or not value:
                continue
            if key in _PATH_KEYS:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    value = str((_REPO_ROOT / path).resolve())
            os.environ.setdefault(key, value)

    # An HF_HOME that arrived through the real environment may still be
    # relative; normalise it so every process agrees on one cache directory.
    current = os.environ.get("HF_HOME")
    if current:
        path = Path(current).expanduser()
        if not path.is_absolute():
            os.environ["HF_HOME"] = str((_REPO_ROOT / path).resolve())


_export_hf_env()
