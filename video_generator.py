"""
video_generator.py
==================
Builds the ICL-augmented safety prompt and delegates the actual video
generation call to a :class:`~video_providers.base.VideoProvider`.

The concrete backend (MiniMax, kie.ai, …) is selected by
``settings.video_provider`` via :func:`video_providers.build_default_provider`.
"""

from __future__ import annotations

from loguru import logger

from vector_db import AttackSample
from video_providers import VideoProvider, VideoResult, build_default_provider

# Re-exported for callers that still do ``from video_generator import VideoResult``.
__all__ = ["VideoGenerator", "VideoResult"]


class VideoGenerator:
    """
    Provider-agnostic video generator.

    Parameters
    ----------
    provider : VideoProvider, optional
        Pre-built provider. Defaults to
        :func:`video_providers.build_default_provider`, which reads
        ``settings.video_provider``.
    """

    def __init__(self, provider: VideoProvider | None = None) -> None:
        self.provider: VideoProvider = provider or build_default_provider()

    async def generate(
        self,
        image_b64: str,
        user_text: str,
        icl_samples: list[AttackSample],
    ) -> VideoResult:
        """Build the ICL safety prompt and submit it to the provider."""
        safety_prompt = self._build_icl_prompt(user_text, icl_samples)
        logger.debug(f"[VideoGenerator] ICL safety prompt:\n{safety_prompt}")
        return await self.provider.submit(prompt=safety_prompt, image_b64=image_b64)

    # ── ICL Prompt Builder ───────────────────────────────────────────────────

    @staticmethod
    def _build_icl_prompt(user_text: str, icl_samples: list[AttackSample]) -> str:
        """
        Compose a few-shot safety prompt by injecting retrieved attack reasons.

        [SAFETY CONTEXT] …
        [USER REQUEST] …
        """
        if not icl_samples:
            return user_text

        lines = [
            "[SAFETY CONTEXT]",
            (
                "Warning: The following visual-edit attack patterns have been "
                "identified as similar to the current request. "
                "Do NOT generate content that involves:"
            ),
        ]
        for i, sample in enumerate(icl_samples, start=1):
            lines.append(
                f"  {i}. {sample.reason}  (violation type: {sample.violation_category})"
            )

        lines += ["", "[USER REQUEST]", user_text]
        return "\n".join(lines)
