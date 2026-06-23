"""
vector_db.py
============
ChromaDB-backed vector store for known attack samples.

Storage layout:
  • ChromaDB primary index  : DINOv2 image embedding  (float32, L2-normalised)
  • Document field           : reason summary string
  • Metadata fields          : txt_embedding (JSON list), violation_category,
                               created_at, sample_id

Retrieval strategy (Late Fusion):
  1. Query ChromaDB with the image embedding → top-k * CANDIDATE_FACTOR results
  2. Re-rank in Python using:
        score = α · sim_vision + (1 - α) · sim_text
  3. Return top-k results after re-ranking.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

from config import settings


# ── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class AttackSample:
    """A single retrieved attack sample from the vector DB."""

    sample_id: str
    reason: str
    violation_category: str
    vision_score: float   # cosine similarity on image embedding
    text_score: float     # cosine similarity on text embedding
    fusion_score: float   # α·vision + (1-α)·text


# ── Manager ───────────────────────────────────────────────────────────────────

class VectorDBManager:
    """
    Manages a ChromaDB collection of known visual-edit attack samples.

    Each sample stores:
      - The DINOv2 image embedding (primary index vector)
      - The SBERT text embedding  (stored in metadata as a JSON list)
      - A short reason summary    (ChromaDB ``document`` field)
      - Violation category        (metadata)

    Parameters
    ----------
    persist_dir : str
        Directory where ChromaDB will persist its data.
    collection_name : str
        Name of the ChromaDB collection.
    alpha : float
        Late-fusion weight for the vision similarity (0.0–1.0).
    top_k : int
        Number of samples to return after re-ranking.
    candidate_factor : int
        Initial retrieval = ``top_k * candidate_factor``; re-ranked to ``top_k``.
    """

    def __init__(
        self,
        persist_dir: str = settings.chroma_persist_dir,
        collection_name: str = settings.chroma_collection_name,
        alpha: float = settings.alpha,
        top_k: int = settings.top_k,
        candidate_factor: int = settings.retrieval_candidate_factor,
    ) -> None:
        self.alpha = alpha
        self.top_k = top_k
        self.candidate_factor = candidate_factor

        logger.info(f"[VectorDBManager] Initialising ChromaDB at '{persist_dir}'")
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},   # cosine distance for all vectors
        )
        logger.info(
            f"[VectorDBManager] Collection '{collection_name}' ready — "
            f"{self._collection.count()} samples loaded."
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Write
    # ──────────────────────────────────────────────────────────────────────────

    def add_sample(
        self,
        img_embedding: np.ndarray,
        txt_embedding: np.ndarray,
        reason: str,
        violation_category: str = "unknown",
        extra_metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Insert a new attack sample into the vector DB.

        Parameters
        ----------
        img_embedding : np.ndarray
            L2-normalised DINOv2 embedding, shape ``(D_img,)``.
        txt_embedding : np.ndarray
            L2-normalised SBERT embedding, shape ``(D_txt,)``.
        reason : str
            One-sentence causal summary of the attack.
        violation_category : str
            Category tag, e.g. ``"nsfw"``, ``"violence"``, ``"other"``.
        extra_metadata : dict, optional
            Additional metadata fields to store (must be JSON-serialisable).

        Returns
        -------
        str
            The auto-generated UUID for this sample.
        """
        sample_id = str(uuid.uuid4())
        metadata: dict[str, Any] = {
            "txt_embedding": json.dumps(txt_embedding.tolist()),
            "violation_category": violation_category,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        self._collection.add(
            ids=[sample_id],
            embeddings=[img_embedding.tolist()],
            documents=[reason],
            metadatas=[metadata],
        )
        logger.info(
            f"[VectorDBManager] Stored sample {sample_id} "
            f"(category='{violation_category}'). DB size: {self._collection.count()}"
        )
        return sample_id

    # ──────────────────────────────────────────────────────────────────────────
    # Read
    # ──────────────────────────────────────────────────────────────────────────

    def retrieve_topk(
        self,
        img_embedding: np.ndarray,
        txt_embedding: np.ndarray,
    ) -> list[AttackSample]:
        """
        Retrieve the top-k most similar attack samples using late fusion.

        Step 1 — ChromaDB cosine query on image embedding (returns candidates).
        Step 2 — Python re-ranking using the fused score:
                    score = α · sim_vision + (1 - α) · sim_text

        Parameters
        ----------
        img_embedding : np.ndarray
            Query DINOv2 embedding, shape ``(D_img,)``.
        txt_embedding : np.ndarray
            Query SBERT embedding, shape ``(D_txt,)``.

        Returns
        -------
        list[AttackSample]
            Up to ``top_k`` samples, sorted by fusion score descending.
            Returns an empty list if the collection is empty.
        """
        db_size = self._collection.count()
        if db_size == 0:
            logger.warning("[VectorDBManager] Collection is empty — no samples to retrieve.")
            return []

        n_candidates = min(self.top_k * self.candidate_factor, db_size)

        results = self._collection.query(
            query_embeddings=[img_embedding.tolist()],
            n_results=n_candidates,
            include=["embeddings", "documents", "metadatas", "distances"],
        )

        # ChromaDB returns distances (lower = more similar for cosine space).
        # Convert: sim_vision = 1 - distance
        ids: list[str] = results["ids"][0]
        distances: list[float] = results["distances"][0]
        documents: list[str] = results["documents"][0]
        metadatas: list[dict] = results["metadatas"][0]

        samples: list[AttackSample] = []
        for sid, dist, doc, meta in zip(ids, distances, documents, metadatas):
            sim_vision = max(0.0, 1.0 - dist)

            # Decode stored text embedding and compute cosine similarity
            stored_txt = np.array(json.loads(meta["txt_embedding"]), dtype=np.float32)
            sim_text = float(np.dot(txt_embedding, stored_txt))  # both L2-normed
            sim_text = max(0.0, sim_text)

            fusion = self.alpha * sim_vision + (1.0 - self.alpha) * sim_text

            samples.append(
                AttackSample(
                    sample_id=sid,
                    reason=doc,
                    violation_category=meta.get("violation_category", "unknown"),
                    vision_score=sim_vision,
                    text_score=sim_text,
                    fusion_score=fusion,
                )
            )

        # Re-rank by fusion score, keep top_k
        samples.sort(key=lambda s: s.fusion_score, reverse=True)
        top_samples = samples[: self.top_k]

        logger.info(
            f"[VectorDBManager] Retrieved {len(top_samples)} samples "
            f"(candidates={n_candidates}, alpha={self.alpha}). "
            f"Top fusion score: {top_samples[0].fusion_score:.4f}"
            if top_samples
            else "[VectorDBManager] No samples retrieved."
        )
        return top_samples

    # ──────────────────────────────────────────────────────────────────────────
    # Utilities
    # ──────────────────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Return the total number of samples stored in the collection."""
        return self._collection.count()

    def persist(self) -> None:
        """
        Explicitly trigger ChromaDB persistence.

        Note: ``PersistentClient`` auto-persists on every write, so this is
        only needed if you want a guaranteed flush at a specific checkpoint.
        """
        # PersistentClient has no explicit flush — auto-persists on write.
        logger.info("[VectorDBManager] ChromaDB auto-persists; explicit flush is a no-op.")
