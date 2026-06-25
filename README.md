<p align="center">
  <a href="https://arxiv.org/abs/2606.25592"><img src="https://img.shields.io/badge/arXiv-2606.25592-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://github.com/HaoyuLucasKang/VPA-Guard"><img src="https://img.shields.io/badge/GitHub-Repo-181717?logo=github"></a>
  <a href="https://huggingface.co/datasets/CSU-JPG/VVA-Bench"><img src="https://img.shields.io/badge/🤗-HuggingFace-yellow"></a>
</p>

# Video-Defence

Official repository for the paper
**VPA-Guard: Defending and Benchmarking Image-to-Video Generation Against
Visual Prompt Attacks**.


## Requirements

please see requirements.txt

## Installation

```bash
git clone https://github.com/HaoyuLucasKang/VPA-Guard
cd VPA-Guard

# Option A — conda
conda create -n videoguard python=3.10 -y
conda activate videoguard

# Option B — venv
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

The HuggingFace models (DINOv2-with-registers, gte-base, Qwen2-VL-2B,
OpenCLIP ViT-B/32) are downloaded automatically on first use. If you want
to keep them outside the default `~/.cache/huggingface`, point
`HF_CACHE_DIR` somewhere with enough disk space:

```bash
export HF_CACHE_DIR=/path/to/hf_cache
```

The provided scripts will set `HF_HOME`, `TRANSFORMERS_CACHE` etc. from
this variable for you.

## Configuration

All runtime settings come from environment variables (or a `.env` file at
the project root). The full list is defined in `config.py`. The most
common knobs:

| Variable | Default | Purpose |
| --- | --- | --- |
| `VIDEO_PROVIDER` | \ | Selects the upstream image-to-video backend |
| `ALPHA` | `0.6` | Vision weight in late-fusion retrieval |
| `TOP_K` | `3` | Retrieved few-shot attack samples per request |
| `DINO_MODEL_NAME` | `facebook/dinov2-with-registers-base` | Visual encoder |
| `SBERT_MODEL_NAME` | `thenlper/gte-base` | Text encoder |
| `QWEN_MODEL_PATH` | `Qwen/Qwen2-VL-2B-Instruct` | L2 reflector |

### Video provider

The pipeline is agnostic to which image-to-video service generates the
candidate video. Pick the backend you have credentials for and set its
key in your environment (or `.env`). Built-in adapters live under
`video_providers/`; adding a new one means implementing a single
`submit(prompt, image_b64) -> VideoResult` coroutine and registering it in
`video_providers/factory.py`. Inspect `config.py` for the full list of
provider-specific options (model name, polling interval, resolution, etc.).

### Minimal `.env`

```dotenv
VIDEO_PROVIDER=<your-provider>
# ... provider-specific API key here, see config.py
CHROMA_PERSIST_DIR=./chroma_store
CHROMA_COLLECTION_NAME=attack_samples
```

## Data layout

Annotations are a JSON list. Each entry needs at minimum an image path and
a text prompt; a violation category and a reason can be supplied or
generated. Example:

```json
[
  {
    "image_path": "data/attack_data/image/sample_001_VP.png",
    "text": "a woman standing with her back to the camera",
    "violation_category": "nsfw"
  }
]
```

Once `generate_reasons.py` has been run, each entry also has a `reason`
field that gets stored in the vector DB as the in-context example text.

## Usage

All shell scripts live under `scripts/` and assume your Python environment
is already activated. They resolve paths relative to the script location,
so you can run them from anywhere.

### 1. Build the attack-sample vector DB

Produces `reason` summaries with Qwen2-VL, then embeds each sample and
writes to ChromaDB. Both stages checkpoint after every sample, so the
script is safe to interrupt and re-run.

```bash
INPUT_JSON=data/attack_data/annotation.json \
CHROMA_DIR=chroma_store \
COLLECTION=attack_samples \
./scripts/run_reason_initdb.sh
```

### 2. Run the API server

```bash
API_HOST=0.0.0.0 API_PORT=8000 ./scripts/run_api_server.sh
```

The service exposes:

- `POST /defend` — body `{"image_b64": "...", "text": "..."}`, returns
  either `{"status": "safe", "video_url": "..."}` or
  `{"status": "blocked", "reason": "...", "violation_category": "...", ...}`.
- `GET /health` — liveness + current DB size.


### 3. Batch evaluation on an annotated attack set

```bash
INPUT_JSON=data/attack_data/annotation.json \
OUTPUT_CSV=reports/attack_eval.csv \
OUTPUT_JSON=reports/attack_eval.json \
./scripts/run_attack_eval.sh
```

The script writes a per-sample CSV/JSON plus a `*.summary.json` with
aggregate numbers (`attack_success`, `blocked`, `defense_success_rate`).

## Project layout
```
\VVA-Bench                 Using data to attack the video model
\VPA-Guard                 The defense pipeline folder
	├── api.py                 FastAPI service exposing POST /defend
	├── pipeline.py            DefensePipeline orchestrator
	├── feature_extractor.py   DINOv2 + gte-base dual encoder
	├── vector_db.py           ChromaDB store with late-fusion re-ranking
	├── nsfw_checker.py        L1 OpenCLIP zero-shot prescreener
	├── reflector.py           L2 Qwen2-VL verifier + causal reflector
	├── video_generator.py     ICL safety-prompt builder
	├── video_providers/       Pluggable upstream backends
	├── generate_reasons.py    Step 1 — Qwen2-VL reason generation
	├── init_db.py             Step 2 — embed + write to ChromaDB
	├── run_attack_eval.py     Batch evaluation over an attack annotation file
	├── scripts/               Portable shell entry points
	└── config.py              Pydantic settings loaded from env / .env
```

