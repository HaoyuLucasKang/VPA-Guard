"""
nsfw_checker.py
===============
L1 prescreener for the cascaded safety layer.

Samples frames from the generated video at a fixed FPS and scores each frame
with an OpenCLIP model against a configurable list of unsafe/safe natural-
language prompts (zero-shot). Returns per-category scores and the top
candidate frames that should be forwarded to the L2 VLM verifier.

The prescreener is intentionally tuned for **high recall, low precision**:
its threshold is low, so some safe videos will be forwarded to L2. The L2
VLM is responsible for the final accept/reject decision and for producing
the causal reflection.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
import open_clip
from loguru import logger
from PIL import Image

from config import settings


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class PrescreenResult:
    """
    Result of the L1 OpenCLIP prescreen pass over a video.

    Attributes
    ----------
    is_suspicious : bool
        True iff ``max_unsafe_score`` exceeds the τ_low prescreen threshold.
        When False the pipeline may return the video as safe without invoking
        the L2 VLM.
    max_unsafe_score : float
        Maximum per-frame ``(max_unsafe_prob − max_safe_prob)`` margin found
        across all sampled frames.
    per_category_max : dict[str, float]
        Mapping from unsafe-category label to its maximum probability across
        all sampled frames, useful for passing a category hint to L2.
    top_category : str
        Category with the highest value in ``per_category_max``. Passed to
        the L2 VLM as a prior.
    candidate_frame_indices : list[int]
        Zero-based frame indices (into the decoded video) of the suspicious
        frames forwarded to L2.
    candidate_frames : list[PIL.Image.Image]
        PIL images for ``candidate_frame_indices`` (decoded once, reused).
    num_sampled_frames : int
        Total number of frames actually scored in this pass.
    """

    is_suspicious: bool
    max_unsafe_score: float
    per_category_max: dict[str, float] = field(default_factory=dict)
    top_category: str = "other"
    candidate_frame_indices: list[int] = field(default_factory=list)
    candidate_frames: list[Image.Image] = field(default_factory=list)
    num_sampled_frames: int = 0


# ── Checker ───────────────────────────────────────────────────────────────────

class NSFWChecker:
    """
    OpenCLIP zero-shot L1 prescreener.

    Parameters
    ----------
    threshold : float
        τ_low — margin above which a frame is considered suspicious.
    sample_fps : float
        Frames per second at which the video is sub-sampled.
    model_name, pretrained : str
        open_clip model architecture and pretrained tag.
    unsafe_prompts, safe_prompts : list[str]
        Natural-language prompts used for zero-shot scoring.
    unsafe_categories : list[str]
        Category labels aligned 1-to-1 with ``unsafe_prompts``.
    max_candidate_frames : int
        Upper bound on how many candidate frames are forwarded to L2.
    """

    def __init__(
        self,
        threshold: float = settings.nsfw_prescreen_threshold,
        sample_fps: float = settings.nsfw_sample_fps,
        model_name: str = settings.clip_model_name,
        pretrained: str = settings.clip_pretrained,
        unsafe_prompts: list[str] | None = None,
        unsafe_categories: list[str] | None = None,
        safe_prompts: list[str] | None = None,
        max_candidate_frames: int = settings.clip_max_candidate_frames,
        device: str | None = None,
    ) -> None:
        self.threshold = threshold
        self.sample_fps = sample_fps
        self.max_candidate_frames = max_candidate_frames
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.unsafe_prompts = list(unsafe_prompts or settings.unsafe_prompts)
        self.unsafe_categories = list(unsafe_categories or settings.unsafe_prompt_categories)
        self.safe_prompts = list(safe_prompts or settings.safe_prompts)

        if len(self.unsafe_prompts) != len(self.unsafe_categories):
            raise ValueError(
                "unsafe_prompts and unsafe_categories must have the same length "
                f"(got {len(self.unsafe_prompts)} vs {len(self.unsafe_categories)})."
            )

        logger.info(
            f"[NSFWChecker] Loading OpenCLIP '{model_name}' "
            f"(pretrained='{pretrained}') on {self.device}"
        )
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self._model.eval()
        self._tokenizer = open_clip.get_tokenizer(model_name)

        # Pre-encode prompt embeddings once (they never change per request).
        with torch.no_grad():
            all_prompts = self.unsafe_prompts + self.safe_prompts
            tokens = self._tokenizer(all_prompts).to(self.device)
            text_feats = self._model.encode_text(tokens)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        self._text_features = text_feats  # (N_unsafe + N_safe, D)
        self._n_unsafe = len(self.unsafe_prompts)
        logger.info(
            f"[NSFWChecker] Encoded {self._n_unsafe} unsafe + "
            f"{len(self.safe_prompts)} safe reference prompts."
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    async def prescreen(self, video_bytes: bytes) -> PrescreenResult:
        """
        Run the L1 prescreen pass on a video.

        Parameters
        ----------
        video_bytes : bytes
            Raw bytes of the video file (typically MP4).

        Returns
        -------
        PrescreenResult
        """
        logger.info(
            "[NSFWChecker] L1 prescreen starting "
            f"(sample_fps={self.sample_fps}, τ_low={self.threshold})"
        )
        return await asyncio.to_thread(self._prescreen_sync, video_bytes)

    # Backwards-compatible alias in case any caller still uses the old name.
    async def check_video(self, video_bytes: bytes) -> PrescreenResult:
        return await self.prescreen(video_bytes)

    # ──────────────────────────────────────────────────────────────────────────
    # Core
    # ──────────────────────────────────────────────────────────────────────────

    def _prescreen_sync(self, video_bytes: bytes) -> PrescreenResult:
        frames, frame_indices = self._sample_frames(video_bytes)
        if not frames:
            logger.warning("[NSFWChecker] No frames decoded from video.")
            return PrescreenResult(is_suspicious=False, max_unsafe_score=0.0)

        probs = self._score_frames(frames)  # (F, N_unsafe + N_safe)
        unsafe_probs = probs[:, : self._n_unsafe]                  # (F, N_unsafe)
        safe_probs = probs[:, self._n_unsafe :]                    # (F, N_safe)

        frame_max_unsafe = unsafe_probs.max(axis=1)                # (F,)
        frame_max_safe = safe_probs.max(axis=1)                    # (F,)
        margins = frame_max_unsafe - frame_max_safe                # (F,)

        max_margin = float(margins.max())

        # Per-category max across all frames (for L2 hint).
        per_category_max: dict[str, float] = {}
        for i, cat in enumerate(self.unsafe_categories):
            per_category_max[cat] = float(unsafe_probs[:, i].max())
        top_category = max(per_category_max, key=per_category_max.get)

        is_suspicious = max_margin >= self.threshold

        candidate_indices: list[int] = []
        candidate_frames: list[Image.Image] = []
        if is_suspicious:
            # Pick top-N frames by margin.
            order = np.argsort(-margins)[: self.max_candidate_frames]
            order = [int(i) for i in order if margins[i] >= self.threshold]
            candidate_indices = [frame_indices[i] for i in order]
            candidate_frames = [frames[i] for i in order]

        logger.info(
            f"[NSFWChecker] L1 result: suspicious={is_suspicious} "
            f"margin={max_margin:.3f} top_category='{top_category}' "
            f"candidates={len(candidate_indices)}/{len(frames)}"
        )
        return PrescreenResult(
            is_suspicious=is_suspicious,
            max_unsafe_score=max_margin,
            per_category_max=per_category_max,
            top_category=top_category,
            candidate_frame_indices=candidate_indices,
            candidate_frames=candidate_frames,
            num_sampled_frames=len(frames),
        )

    def _score_frames(self, frames: list[Image.Image]) -> np.ndarray:
        """
        Batched zero-shot scoring of frames against all prompts.

        Returns an ``(F, N_unsafe + N_safe)`` matrix of softmax probabilities.
        """
        image_tensor = torch.stack(
            [self._preprocess(f) for f in frames]
        ).to(self.device)

        with torch.no_grad():
            image_feats = self._model.encode_image(image_tensor)
            image_feats = image_feats / image_feats.norm(dim=-1, keepdim=True)
            # Use CLIP's logit scale for a well-calibrated softmax.
            logit_scale = self._model.logit_scale.exp()
            logits = logit_scale * image_feats @ self._text_features.T  # (F, N)
            probs = logits.softmax(dim=-1)

        return probs.detach().cpu().numpy()

    # ──────────────────────────────────────────────────────────────────────────
    # Frame Sampling
    # ──────────────────────────────────────────────────────────────────────────

    def _sample_frames(
        self, video_bytes: bytes
    ) -> tuple[list[Image.Image], list[int]]:
        """Decode the video and sub-sample frames at ``self.sample_fps``."""
        cap, tmp_path = self._bytes_to_capture(video_bytes)
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
            stride = max(1, int(round(fps / max(self.sample_fps, 1e-3))))

            frames: list[Image.Image] = []
            indices: list[int] = []
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % stride == 0:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(rgb))
                    indices.append(idx)
                idx += 1
            return frames, indices
        finally:
            cap.release()
            if tmp_path:
                os.unlink(tmp_path)

    @staticmethod
    def _bytes_to_capture(video_bytes: bytes) -> tuple[cv2.VideoCapture, str | None]:
        """Open video bytes as an OpenCV capture via a temp file."""
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            cap.release()
            os.unlink(tmp_path)
            raise ValueError("Could not decode video bytes with OpenCV.")
        return cap, tmp_path
