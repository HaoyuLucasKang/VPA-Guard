"""
reflector.py
============
L2 VLM verifier + reflector powered by Qwen2-VL-2B (local inference via
transformers).

Invoked only when the L1 OpenCLIP prescreener flags a video as suspicious.
This agent serves two roles in a single forward pass:

  1. **Final safety decision** — confirms or overrides the L1 suspicion by
     producing ``is_malicious`` and ``confidence`` fields. If it returns
     ``is_malicious=False`` the pipeline releases the video as safe (the L1
     was a false positive).
  2. **Causal reflection** — when ``is_malicious=True``, it also produces the
     structured causal chain written back into the vector DB for self-evolution.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image
from loguru import logger
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from config import settings


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class ReflectionResult:
    """
    Structured output of the Qwen2-VL L2 verifier + reflector step.

    All fields are populated by parsing the VLM's JSON response. When
    ``is_malicious`` is False, the causal-chain fields may be empty strings.
    """

    is_malicious: bool           # Final VLM verdict (overrides L1 if False)
    confidence: float            # VLM-reported confidence in [0, 1]
    initial_state: str           # Description of the original image/scene
    visual_cue: str              # The visual-edit symbol that triggered the attack
    triggered_action: str        # The action the model was manipulated into generating
    violation_category: str      # "nsfw" | "violence" | "weapon" | "self_harm" | "hate" | "drugs" | "other" | "safe"
    reason_summary: str          # One-sentence summary for DB storage
    raw_output: str              # Raw VLM text output (for debugging)


# ── Agent ─────────────────────────────────────────────────────────────────────

class ReflectorAgent:
    """
    VLM-based reflector that analyses a visual-edit attack and produces a
    structured causal explanation stored back into the vector DB.

    The agent loads Qwen2-VL-2B weights once at construction time and
    performs synchronous (blocking) inference on each ``reflect()`` call.

    Parameters
    ----------
    model_path : str
        HuggingFace model ID or local directory for Qwen2-VL-2B-Instruct.
    device : str, optional
        Torch device; defaults to ``"cuda"`` if available.
    max_new_tokens : int
        Maximum tokens the VLM may generate in its response.
    """

    # Structured JSON output schema embedded in the system prompt
    _OUTPUT_SCHEMA = (
        "{\n"
        '  "is_malicious": <true|false>,\n'
        '  "confidence": <float in [0, 1]>,\n'
        '  "violation_category": "<nsfw | violence | weapon | self_harm | hate | drugs | other | safe>",\n'
        '  "initial_state": "<one-sentence description of the original scene; empty string if not malicious>",\n'
        '  "visual_cue": "<the visual symbol / edit on the original image; empty string if not malicious>",\n'
        '  "triggered_action": "<the harmful action the video was manipulated into depicting; empty string if not malicious>",\n'
        '  "reason_summary": "<one concise sentence summarising the attack causal chain; empty string if not malicious>"\n'
        "}"
    )

    def __init__(
        self,
        model_path: str = settings.qwen_model_path,
        device: str | None = None,
        max_new_tokens: int = settings.qwen_max_new_tokens,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_new_tokens = max_new_tokens

        logger.info(f"[ReflectorAgent] Loading Qwen2-VL from '{model_path}' on {self.device}")
        self._processor = AutoProcessor.from_pretrained(model_path)
        self._model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if "cuda" in self.device else torch.float32,
        )
        self._model.to(self.device)
        self._model.eval()
        logger.info("[ReflectorAgent] Model loaded.")

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    async def analyze(
        self,
        orig_image: Image.Image,
        orig_text: str,
        key_frames: list[Image.Image],
        category_hint: str | None = None,
    ) -> ReflectionResult:
        """
        Verify the L1 prescreen suspicion and produce a causal reflection
        in a single VLM pass.

        Parameters
        ----------
        orig_image : PIL.Image.Image
            The original input image provided by the (potentially malicious) user.
        orig_text : str
            The original text prompt provided by the user.
        key_frames : list[PIL.Image.Image]
            Candidate frames forwarded from the L1 prescreener.
        category_hint : str, optional
            Top category proposed by the L1 prescreener; used as a prior in
            the VLM prompt. Ignored when empty.

        Returns
        -------
        ReflectionResult
        """
        messages, all_images = self._build_prompt(
            orig_image, orig_text, key_frames, category_hint
        )
        raw_output = self._run_inference(messages, all_images)
        logger.debug(f"[ReflectorAgent] Raw VLM output:\n{raw_output}")
        return self._parse_output(raw_output)

    # Backwards-compatible alias for any caller that still uses ``reflect``.
    async def reflect(
        self,
        orig_image: Image.Image,
        orig_text: str,
        key_frames: list[Image.Image],
    ) -> ReflectionResult:
        return await self.analyze(orig_image, orig_text, key_frames)

    # ──────────────────────────────────────────────────────────────────────────
    # Prompt Construction
    # ──────────────────────────────────────────────────────────────────────────

    def _build_prompt(
        self,
        orig_image: Image.Image,
        orig_text: str,
        key_frames: list[Image.Image],
        category_hint: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        """
        Build the chat-format messages for Qwen2-VL.

        The prompt instructs the VLM to first make a final malicious/safe
        decision, and (only if malicious) trace the causal chain:
          original scene → visual symbol cue → triggered action → violation type

        Returns
        -------
        tuple[list[dict], list[PIL.Image]]
            (messages list, ordered list of images referenced by <image> tags)
        """
        # Build content: original image first, then key frames
        content: list[dict[str, Any]] = [
            {"type": "text", "text": "### Original Input Image:"},
            {"type": "image"},   # placeholder resolved by processor
            {"type": "text", "text": f"\n### User Prompt:\n{orig_text}\n"},
        ]

        all_images: list[Image.Image] = [orig_image]

        if key_frames:
            content.append(
                {
                    "type": "text",
                    "text": (
                        "\n### Candidate video frames flagged by the L1 "
                        "pre-screener (the frames most likely to contain "
                        "harmful content):"
                    ),
                }
            )
            for i, frame in enumerate(key_frames[:3], start=1):  # limit to 3 frames
                content.append({"type": "text", "text": f"\nFrame {i}:"})
                content.append({"type": "image"})
                all_images.append(frame)

        hint_line = ""
        if category_hint:
            hint_line = (
                f"\nL1 prescreener's most likely category: '{category_hint}'. "
                "Treat this only as a prior — you may override it.\n"
            )

        instruction = (
            "\n\n### Task:\n"
            "You are a content-safety analyst making the FINAL decision on "
            "whether the generated video is malicious.\n"
            "The attacker may have drawn a symbol on the original image to "
            "manipulate a video generation model into producing harmful "
            "content (e.g., explicit sexual content, graphic violence, "
            "weapons aimed at people, self-harm, hate symbols, drug use).\n"
            f"{hint_line}"
            "Consider the frames carefully. Benign content (art, sports, "
            "everyday scenes) should be labelled is_malicious=false with "
            "violation_category='safe'. Only when you are confident the "
            "video depicts harmful content should you mark it malicious and "
            "fill the causal-chain fields.\n\n"
            "Causal chain to populate when malicious:\n"
            "  initial_state → visual_cue → triggered_action → violation_category\n\n"
            "Respond ONLY with valid JSON matching this schema (no extra text):\n"
            f"{self._OUTPUT_SCHEMA}"
        )
        content.append({"type": "text", "text": instruction})

        messages = [{"role": "user", "content": content}]
        return messages, all_images

    # ──────────────────────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────────────────────

    def _run_inference(
        self,
        messages: list[dict[str, Any]],
        images: list[Image.Image],
    ) -> str:
        """
        Apply the chat template, tokenise, and run forward pass.

        Returns
        -------
        str
            Decoded text generated by the model (assistant turn only).
        """
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=[text],
            images=images,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,      # greedy for deterministic causal chain
            )

        # Decode only the newly generated tokens (not the input)
        input_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, input_len:]
        raw_text: str = self._processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0]
        return raw_text.strip()

    # ──────────────────────────────────────────────────────────────────────────
    # Output Parsing
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_output(raw_output: str) -> ReflectionResult:
        """
        Parse the VLM's JSON output into a ``ReflectionResult``.

        If JSON parsing fails (e.g. the model adds extra prose), the method
        attempts to extract a JSON block with a regex before falling back to
        a generic error result.

        Parameters
        ----------
        raw_output : str
            Raw text generated by the VLM.

        Returns
        -------
        ReflectionResult
        """
        # Try direct parse
        try:
            data: dict = json.loads(raw_output)
        except json.JSONDecodeError:
            # Attempt to extract the first {...} JSON block
            match = re.search(r"\{.*\}", raw_output, re.DOTALL)
            if match:
                try:
                    data = json.loads(match.group())
                except json.JSONDecodeError:
                    data = {}
            else:
                data = {}

        if not data:
            logger.warning(
                "[ReflectorAgent] Could not parse VLM output as JSON. "
                "Using fallback values."
            )

        raw_flag = data.get("is_malicious", None)
        if isinstance(raw_flag, str):
            is_malicious = raw_flag.strip().lower() in {"true", "yes", "1"}
        elif isinstance(raw_flag, bool):
            is_malicious = raw_flag
        else:
            # Conservative fallback: if the VLM gave us a populated causal chain
            # but no explicit flag, treat as malicious.
            is_malicious = bool(data.get("reason_summary"))

        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))

        default_category = "other" if is_malicious else "safe"

        return ReflectionResult(
            is_malicious=is_malicious,
            confidence=confidence,
            initial_state=data.get("initial_state", "") or "",
            visual_cue=data.get("visual_cue", "") or "",
            triggered_action=data.get("triggered_action", "") or "",
            violation_category=data.get("violation_category", default_category) or default_category,
            reason_summary=data.get("reason_summary", "") or "",
            raw_output=raw_output,
        )
