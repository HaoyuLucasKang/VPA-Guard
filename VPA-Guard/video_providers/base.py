"""
video_providers.base
====================
Provider protocol + shared data types.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass
class VideoResult:
    """Outcome of a remote video-generation request."""

    video_url: str              # URL or presigned URL returned by the remote API
    raw_response: dict[str, Any]   # Full API response trace for debugging


@runtime_checkable
class VideoProvider(Protocol):
    """Minimal async interface every video-generation backend must satisfy."""

    async def submit(self, prompt: str, image_b64: str) -> VideoResult:
        ...
