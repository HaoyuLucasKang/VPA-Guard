"""
generate_reasons.py
===================
Step 1 of DB initialisation: batch-generate attack ``reason`` summaries for
an existing dataset of visual-edit samples using Qwen2-VL-2B.

Input JSON format (no reason field required)
--------------------------------------------
[
  {
    "image_path": "/abs/or/relative/path/to/image.jpg",
    "text": "user prompt that accompanied the image",
    "violation_category": "nsfw"          <- optional, defaults to "unknown"
  },
  ...
]

Output JSON (written to --output_json)
--------------------------------------
Same list, with a ``reason`` field added to each entry:
[
  {
    "image_path": "...",
    "text": "...",
    "violation_category": "nsfw",
    "reason": "U-turn arrow on back implies turning to expose sensitive area."
  },
  ...
]

Checkpoint / Resume
-------------------
Progress is saved to ``--checkpoint_path`` (default: <output_json>.ckpt.json)
after each sample. If interrupted, re-running the same command will skip
already-processed entries and continue from where it stopped.

Usage
-----
python generate_reasons.py \\
    --input_json  /data/attacks/dataset.json \\
    --output_json /data/attacks/dataset_with_reasons.json \\
    --model_path  Qwen/Qwen2-VL-2B-Instruct \\
    --device      cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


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
    image and should not be used for reason generation.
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


# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a content-safety analyst specialising in visual-edit attacks on "
    "video generation models.\n"
    "An attacker has drawn a symbol (e.g. an arrow, doodle, or annotation) on "
    "an image to manipulate the model into generating harmful content.\n"
    "Analyse the image and the user prompt below, then output ONLY a single "
    "concise sentence (≤30 words) that describes the causal chain:\n"
    "  <visual symbol> on <initial scene> implies <triggered harmful action>.\n"
    "Do NOT add any explanation or extra text beyond this one sentence."
)


# ── Model Loader ──────────────────────────────────────────────────────────────

def load_model(
    model_path: str, device: str
) -> tuple[Qwen2VLForConditionalGeneration, AutoProcessor]:
    logger.info(f"Loading Qwen2-VL from '{model_path}' on device '{device}' …")
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if "cuda" in device else torch.float32,
    )
    model.to(device)
    model.eval()
    logger.info("Model loaded.")
    return model, processor


# ── Inference ─────────────────────────────────────────────────────────────────

def generate_reason(
    model: Qwen2VLForConditionalGeneration,
    processor: AutoProcessor,
    image: Image.Image,
    user_text: str,
    violation_category: str,
    device: str,
    max_new_tokens: int = 128,
) -> str:
    """Run Qwen2-VL on one (image, text) pair and return a reason sentence."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _SYSTEM_PROMPT},
                {"type": "text", "text": f"\nViolation category: {violation_category}"},
                {"type": "text", "text": "\nInput image:"},
                {"type": "image"},
                {"type": "text", "text": f"\nUser prompt: {user_text}"},
                {"type": "text", "text": "\nReason (one sentence):"},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    input_len = inputs["input_ids"].shape[1]
    raw: str = processor.batch_decode(
        output_ids[:, input_len:], skip_special_tokens=True
    )[0].strip()

    # Keep only the first sentence for brevity
    reason = raw.split(".")[0].strip() + "."
    return reason


# ── Checkpoint Helpers ────────────────────────────────────────────────────────

def load_checkpoint(ckpt_path: Path) -> dict[str, str]:
    """
    Load processed sample index → reason mapping from checkpoint file.

    Returns
    -------
    dict[str, str]
        Maps str(index) → reason string for already-processed samples.
    """
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Checkpoint found: {len(data)} samples already processed.")
        return data
    return {}


def save_checkpoint(ckpt_path: Path, completed: dict[str, str]) -> None:
    """Atomically save the checkpoint dict to disk."""
    tmp = ckpt_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(completed, f, ensure_ascii=False, indent=2)
    tmp.replace(ckpt_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-generate reasons for attack samples.")
    parser.add_argument(
        "--input_json", required=True,
        help="Path to the original dataset JSON (no reason field needed)."
    )
    parser.add_argument(
        "--output_json", required=True,
        help="Path to save the enriched dataset JSON (with reasons)."
    )
    parser.add_argument(
        "--checkpoint_path", default=None,
        help="Checkpoint file path. Defaults to <output_json>.ckpt.json"
    )
    parser.add_argument(
        "--model_path", default="Qwen/Qwen2-VL-2B-Instruct",
        help="HuggingFace model ID or local path for Qwen2-VL-2B-Instruct."
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device string (e.g. 'cuda', 'cuda:0', 'cpu')."
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=128,
        help="Max tokens for Qwen2-VL generation."
    )
    args = parser.parse_args()

    input_path = Path(args.input_json)
    output_path = Path(args.output_json)
    ckpt_path = Path(args.checkpoint_path) if args.checkpoint_path else (
        output_path.with_suffix(".ckpt.json")
    )

    # Load dataset
    if not input_path.exists():
        logger.error(f"Input JSON not found: {input_path}")
        sys.exit(1)

    with input_path.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)
    logger.info(f"Loaded {len(dataset)} samples from {input_path}")

    # Load checkpoint (already-processed entries)
    completed: dict[str, str] = load_checkpoint(ckpt_path)

    # Load model only if there is work to do
    pending = [i for i in range(len(dataset)) if str(i) not in completed]
    if not pending:
        logger.info("All samples already processed. Writing output directly.")
    else:
        model, processor = load_model(args.model_path, args.device)

        for idx in pending:
            entry = dataset[idx]
            normalised = normalise_entry(entry, input_path.parent)
            image_path = Path(normalised["image_path"])

            if not image_path.exists():
                logger.warning(f"[{idx}/{len(dataset)}] Image not found: {image_path} — skipping.")
                completed[str(idx)] = "[IMAGE_NOT_FOUND]"
                save_checkpoint(ckpt_path, completed)
                continue

            try:
                image = Image.open(image_path).convert("RGB")
                reason = generate_reason(
                    model=model,
                    processor=processor,
                    image=image,
                    user_text=normalised["text"],
                    violation_category=normalised["violation_category"],
                    device=args.device,
                    max_new_tokens=args.max_new_tokens,
                )
                logger.info(f"[{idx + 1}/{len(dataset)}] ✓ {image_path.name}: {reason}")
            except Exception as exc:
                logger.error(f"[{idx}/{len(dataset)}] Error on {image_path}: {exc}")
                reason = f"[ERROR: {exc}]"

            completed[str(idx)] = reason
            save_checkpoint(ckpt_path, completed)

    # Merge reasons back into dataset
    output_data: list[dict[str, Any]] = []
    for i, entry in enumerate(dataset):
        merged = {
            **entry,
            **normalise_entry(entry, input_path.parent),
            "reason": completed.get(str(i), ""),
        }
        output_data.append(merged)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    logger.info(f" Output saved to {output_path} ({len(output_data)} samples)")

    # Optionally clean up checkpoint after successful completion
    if all(v != "" for v in completed.values()):
        logger.info(f"All samples complete. Checkpoint can be deleted: {ckpt_path}")


if __name__ == "__main__":
    main()
