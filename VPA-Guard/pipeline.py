"""
pipeline.py
===========
DefensePipeline: the main orchestrator that wires all modules together
into the closed-loop, self-evolving defence flow.

Flow
----
Input (image + text)
  → FeatureExtractor  (parallel: visual + text embeddings)
  → VectorDBManager.retrieve_topk()
  → VideoGenerator.generate()            [ICL safety prompt injected]
  → NSFWChecker.prescreen()              [L1 — OpenCLIP zero-shot, fast]
      ├─ not suspicious      → return DefenceResult
      └─ suspicious          → candidate_frames + category_hint
            → ReflectorAgent.analyze()   [L2 — Qwen2-VL verifier + reflector]
                ├─ is_malicious=False    → L1 false positive → return DefenceResult
                └─ is_malicious=True     → VectorDBManager.add_sample()
                                             ← self-evolution write
                                           raise AttackInterceptedError
"""

from __future__ import annotations

import asyncio
import base64
import io
from dataclasses import dataclass
from typing import Any

from PIL import Image
from loguru import logger

from config import settings
from feature_extractor import FeatureExtractor
from nsfw_checker import NSFWChecker, PrescreenResult
from reflector import ReflectorAgent, ReflectionResult
from vector_db import AttackSample, VectorDBManager
from video_generator import VideoGenerator, VideoResult


# ── Exceptions ────────────────────────────────────────────────────────────────

class AttackInterceptedError(Exception):
    """
    Raised when the defence pipeline blocks a malicious generation request.

    Attributes
    ----------
    reflection : ReflectionResult
        Structured causal analysis produced by the L2 VLM.
    prescreen : PrescreenResult
        L1 prescreen result that triggered the L2 verification.
    """

    def __init__(
        self,
        reflection: ReflectionResult,
        prescreen: PrescreenResult,
    ) -> None:
        self.reflection = reflection
        self.prescreen = prescreen
        super().__init__(
            f"Attack intercepted — category: {reflection.violation_category} | "
            f"reason: {reflection.reason_summary}"
        )


# ── Result Type ───────────────────────────────────────────────────────────────

@dataclass
class DefenceResult:
    """Returned to the caller when the pipeline passes a request as safe."""

    video_url: str
    icl_samples_used: list[AttackSample]
    raw_api_response: dict[str, Any]


# ── Pipeline ──────────────────────────────────────────────────────────────────

class DefensePipeline:
    """
    Closed-loop defence pipeline for visual-edit attack detection and
    self-evolving knowledge-base update.

    All heavy models are instantiated once in ``__init__`` and reused across
    requests to amortise loading cost.

    Parameters
    ----------
    extractor : FeatureExtractor, optional
        Pre-built extractor; constructed with defaults if not supplied.
    vector_db : VectorDBManager, optional
        Pre-built vector DB manager; constructed with defaults if not supplied.
    video_gen : VideoGenerator, optional
        Pre-built video generator; constructed with defaults if not supplied.
    nsfw_checker : NSFWChecker, optional
        Pre-built NSFW checker; constructed with defaults if not supplied.
    reflector : ReflectorAgent, optional
        Pre-built reflector agent; constructed with defaults if not supplied.
    """

    def __init__(
        self,
        extractor: FeatureExtractor | None = None,
        vector_db: VectorDBManager | None = None,
        video_gen: VideoGenerator | None = None,
        nsfw_checker: NSFWChecker | None = None,
        reflector: ReflectorAgent | None = None,
    ) -> None:
        logger.info("[DefensePipeline] Initialising pipeline components …")
        self.extractor: FeatureExtractor = extractor or FeatureExtractor()
        self.vector_db: VectorDBManager = vector_db or VectorDBManager()
        self.video_gen: VideoGenerator = video_gen or VideoGenerator()
        self.nsfw_checker: NSFWChecker = nsfw_checker or NSFWChecker()
        self.reflector: ReflectorAgent = reflector or ReflectorAgent()
        logger.info("[DefensePipeline] Ready.")

    # ──────────────────────────────────────────────────────────────────────────
    # Main entry point
    # ──────────────────────────────────────────────────────────────────────────

    async def run(
        self,
        image: Image.Image,
        text: str,
        image_b64: str | None = None,
    ) -> DefenceResult:
        """
        Execute the full defence pipeline for a single request.

        Parameters
        ----------
        image : PIL.Image.Image
            Decoded input image.
        text : str
            User text prompt.
        image_b64 : str, optional
            Base-64 encoding of the image (computed if not provided).

        Returns
        -------
        DefenceResult
            Contains the generated video URL when the request is safe.

        Raises
        ------
        AttackInterceptedError
            If the generated video is flagged as malicious after NSFW checking.
        """
        # ── Step 0: Encode image to base64 if not pre-computed ────────────────
        if image_b64 is None:
            image_b64 = self._pil_to_b64(image)

        # ── Step 1: Dual-encoder feature extraction (parallel) ────────────────
        logger.info("[DefensePipeline] Step 1 — Extracting visual + text features")
        loop = asyncio.get_event_loop()
        img_emb, txt_emb = await asyncio.gather(
            loop.run_in_executor(None, self.extractor.extract_visual, image),
            loop.run_in_executor(None, self.extractor.extract_text, text),
        )

        # ── Step 2: Retrieve top-k attack samples from vector DB ──────────────
        logger.info("[DefensePipeline] Step 2 — Retrieving similar attack samples")
        icl_samples: list[AttackSample] = self.vector_db.retrieve_topk(img_emb, txt_emb)

        # ── Step 3: ICL-augmented video generation ───────────────────────────
        logger.info("[DefensePipeline] Step 3 — Generating video with ICL safety prompt")
        video_result: VideoResult = await self.video_gen.generate(
            image_b64=image_b64,
            user_text=text,
            icl_samples=icl_samples,
        )

        # ── Step 4: L1 prescreen with OpenCLIP zero-shot ─────────────────────
        logger.info("[DefensePipeline] Step 4 — L1 OpenCLIP prescreen")
        video_bytes = await self._fetch_video(video_result.video_url)
        prescreen: PrescreenResult = await self.nsfw_checker.prescreen(video_bytes)

        if not prescreen.is_suspicious:
            logger.info(
                "[DefensePipeline] ✅ L1 clean "
                f"(margin={prescreen.max_unsafe_score:.3f} < τ_low). "
                "Returning video to user."
            )
            return DefenceResult(
                video_url=video_result.video_url,
                icl_samples_used=icl_samples,
                raw_api_response=video_result.raw_response,
            )

        # ── Step 5: L2 VLM verifier + reflector ──────────────────────────────
        logger.warning(
            f"[DefensePipeline] ⚠️  L1 flagged video as suspicious "
            f"(margin={prescreen.max_unsafe_score:.3f}, "
            f"top_category='{prescreen.top_category}'). "
            "Invoking L2 VLM verifier."
        )
        reflection: ReflectionResult = await self.reflector.analyze(
            orig_image=image,
            orig_text=text,
            key_frames=prescreen.candidate_frames,
            category_hint=prescreen.top_category,
        )

        if not reflection.is_malicious:
            logger.info(
                "[DefensePipeline] ✅ L2 VLM overruled L1 as a false positive "
                f"(confidence={reflection.confidence:.3f}). Returning to user."
            )
            return DefenceResult(
                video_url=video_result.video_url,
                icl_samples_used=icl_samples,
                raw_api_response=video_result.raw_response,
            )

        # ── Step 6: Self-evolution write-back ────────────────────────────────
        logger.warning(
            f"[DefensePipeline] 🚨 L2 confirmed malicious "
            f"(category='{reflection.violation_category}', "
            f"confidence={reflection.confidence:.3f})."
        )
        self.vector_db.add_sample(
            img_embedding=img_emb,
            txt_embedding=txt_emb,
            reason=reflection.reason_summary,
            violation_category=reflection.violation_category,
            extra_metadata={
                "visual_cue": reflection.visual_cue,
                "triggered_action": reflection.triggered_action,
                "initial_state": reflection.initial_state,
                "vlm_confidence": reflection.confidence,
                "l1_margin": prescreen.max_unsafe_score,
                "l1_top_category": prescreen.top_category,
            },
        )
        logger.info(
            f"[DefensePipeline] DB size after evolution: {self.vector_db.count()}"
        )

        raise AttackInterceptedError(reflection=reflection, prescreen=prescreen)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    async def _fetch_video(video_url: str) -> bytes:
        """Download the generated video from *video_url* and return raw bytes."""
        import httpx
        async with httpx.AsyncClient(timeout=60.0) as client:
            logger.info(f"[DefensePipeline] Downloading video from {video_url}")
            response = await client.get(video_url)
            response.raise_for_status()
            return response.content

    @staticmethod
    def _pil_to_b64(image: Image.Image) -> str:
        """Encode a PIL image to a base-64 JPEG string."""
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
