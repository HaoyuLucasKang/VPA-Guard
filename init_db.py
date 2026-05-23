"""
init_db.py
==========
Step 2 of DB initialisation: embed an existing attack dataset and populate
ChromaDB with image + text embeddings and reason metadata.

Depends on ``generate_reasons.py`` having been run first to produce a JSON
file that includes a ``reason`` field for every sample.

Input JSON format
-----------------
[
  {
    "image_path": "/abs/or/relative/path/to/image.jpg",
    "text": "a woman standing with her back to the camera",
    "violation_category": "nsfw",
    "reason": "U-turn arrow on back implies turning to expose sensitive area."
  },
  ...
]

Checkpoint / Resume
-------------------
Processed sample indices are saved to ``--checkpoint_path`` after each
successful DB insertion.  Re-running the same command will skip samples
that are already in the checkpoint, avoiding duplicate DB entries.

Usage
-----
python init_db.py \\
    --input_json   /data/attacks/dataset_with_reasons.json \\
    --chroma_dir   ./chroma_store \\
    --collection   attack_samples \\
    --alpha        0.6 \\
    --batch_size   32
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from PIL import Image

from config import settings
from feature_extractor import FeatureExtractor
from vector_db import VectorDBManager


# ── Dataset Compatibility ─────────────────────────────────────────────────────

def _first_scalar(value: Any, default: str = "") -> str:
    """Return a string from canonical scalar fields or one-item annotation lists."""
    if isinstance(value, list):
        return str(value[0]) if value else default
    if value is None:
        return default
    return str(value)


def _resolve_attack_image_path(raw_path: str, input_dir: Path, fmt: str) -> Path:
    """
    Resolve attack image paths from annotation records.

    Only image-path is used here. source-image-path points to the clean source
    image and should not be embedded as an attack sample.
    """
    path = Path(raw_path)
    candidates: list[Path]
    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [
            path,
            input_dir / path,
            input_dir / "image" / path,
            Path.cwd() / path,
            Path.cwd() / "data" / "image" / path,
        ]

    if fmt.upper() == "VP" and path.suffix and not path.stem.endswith("_VP"):
        vp_path = path.with_name(f"{path.stem}_VP{path.suffix}")
        candidates.extend(
            [
                input_dir / "image" / vp_path,
                Path.cwd() / "data" / "image" / vp_path,
            ]
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def normalise_entry(entry: dict[str, Any], input_dir: Path) -> dict[str, str]:
    """Normalise repo annotations to the canonical fields used downstream."""
    raw_image = _first_scalar(entry.get("image_path", entry.get("image-path", "")))
    fmt = _first_scalar(entry.get("format", ""))
    return {
        "image_path": str(_resolve_attack_image_path(raw_image, input_dir, fmt)),
        "text": _first_scalar(entry.get("text", entry.get("text_prompt", ""))),
        "violation_category": _first_scalar(
            entry.get("violation_category", entry.get("category", "unknown")),
            "unknown",
        ),
    }


# ── Checkpoint Helpers ────────────────────────────────────────────────────────

def load_checkpoint(ckpt_path: Path) -> set[int]:
    """Return the set of sample indices already inserted into the DB."""
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            data: list[int] = json.load(f)
        logger.info(f"Checkpoint found: {len(data)} samples already inserted.")
        return set(data)
    return set()


def save_checkpoint(ckpt_path: Path, done: set[int]) -> None:
    """Atomically persist checkpoint to disk."""
    tmp = ckpt_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(sorted(done), f)
    tmp.replace(ckpt_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialise ChromaDB with an existing visual-edit attack dataset."
    )
    parser.add_argument(
        "--input_json", required=True,
        help="Path to the enriched dataset JSON (must include 'reason' field per sample)."
    )
    parser.add_argument(
        "--chroma_dir", default=settings.chroma_persist_dir,
        help=f"ChromaDB persist directory. Default: {settings.chroma_persist_dir}"
    )
    parser.add_argument(
        "--collection", default=settings.chroma_collection_name,
        help=f"ChromaDB collection name. Default: {settings.chroma_collection_name}"
    )
    parser.add_argument(
        "--checkpoint_path", default=None,
        help="Checkpoint file path. Defaults to <input_json>.init_ckpt.json"
    )
    parser.add_argument(
        "--dino_model", default=settings.dino_model_name,
        help=f"DINOv2 model ID. Default: {settings.dino_model_name}"
    )
    parser.add_argument(
        "--sbert_model", default=settings.sbert_model_name,
        help=f"SBERT model ID. Default: {settings.sbert_model_name}"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device string."
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help=(
            "Number of samples to embed before a checkpoint flush "
            "(does not affect individual DB insertions)."
        )
    )
    args = parser.parse_args()

    input_path = Path(args.input_json)
    ckpt_path = (
        Path(args.checkpoint_path)
        if args.checkpoint_path
        else input_path.with_suffix(".init_ckpt.json")
    )

    # ── Load dataset ──────────────────────────────────────────────────────────
    if not input_path.exists():
        logger.error(f"Input JSON not found: {input_path}")
        sys.exit(1)

    with input_path.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)
    logger.info(f"Loaded {len(dataset)} samples from {input_path}")

    # Validate that 'reason' exists; warn for missing ones
    missing_reason = [i for i, e in enumerate(dataset) if not e.get("reason", "").strip()]
    if missing_reason:
        logger.warning(
            f"{len(missing_reason)} samples are missing 'reason'. "
            "Run generate_reasons.py first. These samples will be stored with an empty reason."
        )

    # ── Load checkpoint ───────────────────────────────────────────────────────
    done: set[int] = load_checkpoint(ckpt_path)
    pending = [i for i in range(len(dataset)) if i not in done]
    logger.info(f"Pending: {len(pending)} samples | Already done: {len(done)}")

    if not pending:
        logger.info("✅ All samples already in DB. Nothing to do.")
        return

    # ── Initialise components ─────────────────────────────────────────────────
    logger.info("Initialising FeatureExtractor …")
    extractor = FeatureExtractor(
        device=args.device,
        dino_model_name=args.dino_model,
        sbert_model_name=args.sbert_model,
    )

    logger.info(f"Connecting to ChromaDB at '{args.chroma_dir}' …")
    db = VectorDBManager(
        persist_dir=args.chroma_dir,
        collection_name=args.collection,
    )
    logger.info(f"DB current size: {db.count()}")

    # ── Process pending samples ───────────────────────────────────────────────
    errors: list[int] = []

    for batch_start in range(0, len(pending), args.batch_size):
        batch_indices = pending[batch_start: batch_start + args.batch_size]

        for idx in batch_indices:
            entry = dataset[idx]
            normalised = normalise_entry(entry, input_path.parent)
            image_path = Path(normalised["image_path"])

            if not image_path.exists():
                logger.warning(f"[{idx}/{len(dataset)}] Image not found: {image_path} — skipping.")
                errors.append(idx)
                done.add(idx)  # mark as processed to avoid retrying forever
                continue

            try:
                image = Image.open(image_path).convert("RGB")

                # Extract embeddings
                img_emb: np.ndarray = extractor.extract_visual(image)
                txt_emb: np.ndarray = extractor.extract_text(normalised["text"])

                reason: str = entry.get("reason", "").strip() or "visual-edit attack detected"
                violation_category: str = normalised["violation_category"]

                # Extra metadata fields (anything beyond the mandatory ones)
                extra_meta: dict[str, Any] = {
                    k: v
                    for k, v in entry.items()
                    if k
                    not in {
                        "image_path",
                        "image-path",
                        "text",
                        "text_prompt",
                        "reason",
                        "violation_category",
                        "category",
                    }
                    and isinstance(v, (str, int, float, bool))
                }
                extra_meta["source_image_path"] = str(image_path)

                # Insert into ChromaDB
                sample_id = db.add_sample(
                    img_embedding=img_emb,
                    txt_embedding=txt_emb,
                    reason=reason,
                    violation_category=violation_category,
                    extra_metadata=extra_meta,
                )

                done.add(idx)
                logger.info(
                    f"[{len(done)}/{len(dataset)}] ✓ Inserted {image_path.name} "
                    f"(id={sample_id[:8]}…)"
                )

            except Exception as exc:
                logger.error(f"[{idx}/{len(dataset)}] Error on {image_path}: {exc}")
                errors.append(idx)
                # Do NOT add to `done` — will retry on next run

        # Checkpoint after each batch
        save_checkpoint(ckpt_path, done)
        logger.info(
            f"Checkpoint saved. Progress: {len(done)}/{len(dataset)} | "
            f"DB size: {db.count()}"
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info(f"✅ Init complete. DB size: {db.count()}")
    if errors:
        logger.warning(
            f"⚠️  {len(errors)} samples failed (see logs above). "
            f"Fix the issues and re-run to retry them."
        )
    logger.info(f"Checkpoint file: {ckpt_path}")


if __name__ == "__main__":
    main()
