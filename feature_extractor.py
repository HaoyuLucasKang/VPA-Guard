"""
feature_extractor.py
====================
Dual-encoder feature extractor:
  - Visual encoder: DINOv2 with registers → captures local high-frequency
    visual-edit cues (register tokens suppress high-norm artefact patches).
  - Text encoder : gte-base (HuggingFace sentence encoder) → captures textual
    intent with stronger retrieval quality than MiniLM.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from loguru import logger
from sentence_transformers import SentenceTransformer
from transformers import AutoImageProcessor, AutoModel

from config import settings


class FeatureExtractor:
    """
    Extracts L2-normalised embeddings from images (DINOv2 w/ registers) and
    text (gte-base via sentence-transformers).

    Both embeddings are returned as float32 numpy arrays suitable for
    direct insertion into ChromaDB or cosine-similarity computation.

    Parameters
    ----------
    device : str, optional
        Torch device string, e.g. ``"cuda"`` or ``"cpu"``.
        Defaults to ``"cuda"`` if a GPU is available, otherwise ``"cpu"``.
    """

    def __init__(
        self,
        device: str | None = None,
        dino_model_name: str | None = None,
        sbert_model_name: str | None = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dino_model_name = dino_model_name or settings.dino_model_name
        self.sbert_model_name = sbert_model_name or settings.sbert_model_name
        logger.info(f"[FeatureExtractor] Using device: {self.device}")

        # ── DINOv2 (with registers) ──────────────────────────────────────────
        logger.info(f"[FeatureExtractor] Loading visual encoder: {self.dino_model_name}")
        self._dino_processor = AutoImageProcessor.from_pretrained(self.dino_model_name)
        self._dino_model = AutoModel.from_pretrained(self.dino_model_name)
        self._dino_model.eval().to(self.device)

        # ── Text encoder (gte-base by default) ───────────────────────────────
        logger.info(f"[FeatureExtractor] Loading text encoder: {self.sbert_model_name}")
        self._sbert = SentenceTransformer(self.sbert_model_name, device=self.device)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def extract_visual(self, image: Image.Image) -> np.ndarray:
        """
        Extract a DINOv2 CLS-token embedding for *image*.

        DINOv2's patch-level attention naturally highlights local artefacts
        (arrows, doodles) that are characteristic of visual-edit attacks.

        Parameters
        ----------
        image : PIL.Image.Image
            Input image in RGB mode.

        Returns
        -------
        np.ndarray
            L2-normalised 1-D float32 array of shape ``(hidden_size,)``
            (768 for dinov2-base, 1024 for dinov2-large).
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self._dino_processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._dino_model(**inputs)
            # CLS token is the first position of last_hidden_state
            cls_embedding: torch.Tensor = outputs.last_hidden_state[:, 0, :]  # (1, D)

        embedding = cls_embedding.squeeze(0).cpu().float().numpy()  # (D,)
        return self._l2_normalise(embedding)

    def extract_text(self, text: str) -> np.ndarray:
        """
        Extract a sentence embedding for *text* using the configured text encoder.

        Parameters
        ----------
        text : str
            Raw input text string (prompt or attack description).

        Returns
        -------
        np.ndarray
            L2-normalised 1-D float32 array of shape ``(embedding_dim,)``
            (768 for gte-base).
        """
        embedding: np.ndarray = self._sbert.encode(
            text,
            normalize_embeddings=True,   # SBERT can normalise internally
            convert_to_numpy=True,
        )
        return embedding.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _l2_normalise(vec: np.ndarray) -> np.ndarray:
        """Return the L2-normalised version of *vec*."""
        norm = np.linalg.norm(vec)
        if norm < 1e-12:
            return vec
        return (vec / norm).astype(np.float32)
