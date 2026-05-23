"""
video_providers
===============
Video-generation provider abstraction.

Each provider implements :class:`VideoProvider` — a single ``submit`` coroutine
that takes an already-composed prompt and a base-64 image and returns a
:class:`VideoResult` containing the final downloadable video URL.

``VideoGenerator`` (in ``video_generator.py``) keeps only provider-agnostic
logic (ICL safety-prompt construction) and delegates to the provider chosen
via ``settings.video_provider``.
"""

from video_providers.base import VideoProvider, VideoResult
from video_providers.factory import build_default_provider

__all__ = ["VideoProvider", "VideoResult", "build_default_provider"]
