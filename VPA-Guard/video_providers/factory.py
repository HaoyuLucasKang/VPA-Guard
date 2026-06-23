"""
video_providers.factory
=======================
Builds the :class:`VideoProvider` selected by ``settings.video_provider``.
"""

from __future__ import annotations

from loguru import logger

from config import settings
from video_providers.base import VideoProvider


def build_default_provider() -> VideoProvider:
    name = (settings.video_provider or "minimax").lower()
    logger.info(f"[video_providers] Using provider: {name}")

    if name == "kieai":
        from video_providers.kieai import KieAiProvider
        return KieAiProvider()
    if name == "minimax":
        from video_providers.minimax import MiniMaxProvider
        return MiniMaxProvider()

    raise ValueError(
        f"Unknown video_provider='{name}'. "
        f"Valid choices: 'minimax', 'kieai'."
    )
