"""Thin HTTP client used by the Streamlit UI.

The UI never imports SQLAlchemy models or the ML stack. It talks to the FastAPI
backend over the same public API the (archived) React client used, so the
Streamlit app and any other client see identical contracts.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import httpx

from config import API_BASE_URL, ENDPOINTS


class BackendError(RuntimeError):
    """Raised when the backend is unreachable or returns a non-2xx response."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class ApiClient:
    def __init__(self, base_url: str = API_BASE_URL, timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    # -- internals ------------------------------------------------------
    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:  # connection refused, timeout, DNS...
            raise BackendError(
                f"Cannot reach the backend at {self.base_url}. "
                f"Start it with: uvicorn app.main:app --port 8000 ({exc})"
            ) from exc

        if response.status_code >= 400:
            detail: Any
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise BackendError(str(detail), status_code=response.status_code)
        if not response.content:
            return None
        return response.json()

    # -- health / videos -------------------------------------------------
    def health(self) -> Dict[str, Any]:
        return self._request("GET", ENDPOINTS["health"])

    def health_db(self) -> Dict[str, Any]:
        return self._request("GET", ENDPOINTS["health_db"])

    def list_videos(self) -> Dict[str, Any]:
        return self._request("GET", ENDPOINTS["videos"])

    def get_video(self, video_id: str) -> Dict[str, Any]:
        return self._request("GET", ENDPOINTS["video"].format(video_id=video_id))

    def upload_video(self, filename: str, content: bytes, mime: str) -> Dict[str, Any]:
        return self._request(
            "POST",
            ENDPOINTS["videos"],
            files={"file": (filename, content, mime or "video/mp4")},
        )

    # -- search ----------------------------------------------------------
    def search(
        self,
        query: str,
        video_id: Optional[str] = None,
        top_k: int = 10,
        min_score: float = -1.0,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            ENDPOINTS["search"],
            json={
                "query": query,
                "video_id": video_id or None,
                "top_k": top_k,
                "min_score": min_score,
            },
        )

    def graph_search(
        self,
        query: str,
        video_id: Optional[str] = None,
        top_k: int = 10,
        graph_depth: int = 2,
        min_score: float = -1.0,
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            ENDPOINTS["graph_search"],
            json={
                "query": query,
                "video_id": video_id or None,
                "top_k": top_k,
                "graph_depth": graph_depth,
                "min_score": min_score,
            },
        )

    def get_video_graph(self, video_id: str) -> Dict[str, Any]:
        return self._request("GET", ENDPOINTS["video_graph"].format(video_id=video_id))

    def generate_clip(self, frame_id: str) -> Dict[str, Any]:
        return self._request("POST", ENDPOINTS["clip"].format(frame_id=frame_id))


def ready_videos(videos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Only videos whose indexing finished can produce search results."""
    return [v for v in videos if v.get("status") == "ready"]
