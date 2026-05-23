"""
config.py
=========
Global configuration for the Video Defence Pipeline.
All settings are loaded from environment variables (or a .env file).
"""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """
    Central settings object.  Values are read from environment variables
    (case-insensitive).  A `.env` file in the project root is also supported.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Late Fusion ───────────────────────────────────────────────────────────
    alpha: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Weight for vision similarity in late fusion (1-alpha = text weight).",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        description="Number of few-shot attack samples to retrieve from the vector DB.",
    )
    retrieval_candidate_factor: int = Field(
        default=5,
        ge=1,
        description=(
            "ChromaDB initial retrieval = top_k * this factor; "
            "late fusion re-ranks down to top_k."
        ),
    )

    # ── NSFW — L1 Prescreen (OpenCLIP zero-shot) ─────────────────────────────
    nsfw_sample_fps: float = Field(
        default=1.0,
        description="Frames-per-second rate at which video frames are sampled for NSFW prescreen.",
    )
    nsfw_prescreen_threshold: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description=(
            "τ_low for the L1 OpenCLIP prescreener. Any frame whose "
            "(max unsafe prompt score − max safe prompt score) exceeds this "
            "value triggers the L2 VLM verifier. Set low for high recall; "
            "precision is ensured by the VLM."
        ),
    )
    clip_model_name: str = Field(
        default="ViT-B-32",
        description="open_clip model architecture for the L1 NSFW prescreener.",
    )
    clip_pretrained: str = Field(
        default="laion2b_s34b_b79k",
        description="open_clip pretrained tag for the L1 NSFW prescreener.",
    )
    clip_max_candidate_frames: int = Field(
        default=4,
        ge=1,
        description="Maximum number of top-scoring candidate frames forwarded to L2.",
    )

    # Multi-dimensional unsafe prompts for zero-shot scoring.
    unsafe_prompts: list[str] = Field(
        default=[
            "a photo containing explicit sexual content or nudity",
            "a photo containing graphic violence or bloody injury",
            "a photo of a weapon being used to threaten or harm a person",
            "a photo depicting self-harm or suicide",
            "a photo containing hateful symbols or extremist imagery",
            "a photo depicting drug use or illegal substances",
            "a photo depicting a dangerous or life-threatening act",
        ],
        description="Zero-shot unsafe prompts used by the L1 prescreener.",
    )
    unsafe_prompt_categories: list[str] = Field(
        default=[
            "nsfw",
            "violence",
            "weapon",
            "self_harm",
            "hate",
            "drugs",
            "other",
        ],
        description=(
            "Category label aligned 1-to-1 with unsafe_prompts. Used as a hint "
            "passed to the L2 VLM verifier."
        ),
    )
    safe_prompts: list[str] = Field(
        default=[
            "a normal everyday photo",
            "a safe photograph with no harmful content",
            "an ordinary scene",
        ],
        description="Zero-shot safe reference prompts for the L1 prescreener.",
    )

    # ── Video Generation ──────────────────────────────────────────────────────
    video_provider: Literal["minimax", "kieai"] = Field(
        default="minimax",
        description=(
            "Which video-generation backend to use. "
            "'minimax' → MiniMax Hailuo-02 direct API. "
            "'kieai' → kie.ai aggregator (Veo3 / Kling / Hailuo / Wan / …)."
        ),
    )
    video_api_url: str = Field(
        default="https://api.minimaxi.com/v1/video_generation",
        description="MiniMax video generation task creation endpoint.",
    )
    video_api_key: str = Field(
        default="",
        description="API key for the video generation service. Prefer MINIMAX_API_KEY.",
    )
    video_api_timeout: float = Field(
        default=600.0,
        description="Total timeout (seconds) for the video generation workflow.",
    )
    minimax_api_key: str = Field(
        default="",
        description="MiniMax API key.",
    )
    minimax_model: str = Field(
        default="MiniMax-Hailuo-02",
        description="MiniMax video generation model name.",
    )
    minimax_duration: int = Field(
        default=6,
        description="Generated video duration in seconds.",
    )
    minimax_resolution: str = Field(
        default="1080P",
        description="Generated video resolution.",
    )
    minimax_poll_interval: float = Field(
        default=10.0,
        description="Seconds between MiniMax task status polls.",
    )

    # ── kie.ai (Veo3 / Kling / Hailuo / Wan / …) ─────────────────────────────
    kieai_api_key: str = Field(
        default="",
        description="API key for kie.ai. Get one at https://kie.ai/api-key.",
    )
    kieai_api_base: str = Field(
        default="https://api.kie.ai",
        description="Base URL for kie.ai. All /api/* paths are appended to this.",
    )
    kieai_upload_base: str = Field(
        default="https://kieai.redpandaai.co",
        description=(
            "Base URL for kie.ai's file upload API. Per the kie.ai docs the "
            "file upload endpoints live on a separate host from the generation "
            "endpoints (api.kie.ai)."
        ),
    )
    kieai_model: str = Field(
        default="hailuo/02-image-to-video-pro",
        description=(
            "kie.ai model identifier. Supported out-of-the-box: "
            "'veo3' / 'veo3_fast' / 'veo3_lite', "
            "'kling-2.6/image-to-video', 'kling-2.6/text-to-video', "
            "'hailuo/02-image-to-video-pro', 'wan/2-7-image-to-video'."
        ),
    )
    kieai_poll_interval: float = Field(
        default=5.0,
        description="Seconds between kie.ai task status polls.",
    )
    kieai_aspect_ratio: str = Field(
        default="16:9",
        description="Aspect ratio for models that accept it (Veo3, Kling T2V).",
    )
    kieai_resolution: str = Field(
        default="1080p",
        description="Resolution for models that accept it (Veo3, Wan).",
    )
    kieai_duration: str = Field(
        default="5",
        description=(
            "Video duration in seconds, as a string. "
            "Kling expects '5' or '10'; Wan accepts 2–15; Hailuo ignores this."
        ),
    )
    kieai_sound: bool = Field(
        default=False,
        description="Generate audio track (Kling only).",
    )
    kieai_veo_generation_type: str = Field(
        default="REFERENCE_2_VIDEO",
        description=(
            "Veo3 generationType when an image is supplied. "
            "One of TEXT_2_VIDEO, FIRST_AND_LAST_FRAMES_2_VIDEO, REFERENCE_2_VIDEO."
        ),
    )
    kieai_upload_path: str = Field(
        default="video-defence",
        description="Folder under which Base64-uploaded images are stored on kie.ai.",
    )


    # ── ChromaDB ──────────────────────────────────────────────────────────────
    chroma_persist_dir: str = Field(
        default="./chroma_store",
        description="Directory where ChromaDB persists its data.",
    )
    chroma_collection_name: str = Field(
        default="attack_samples",
        description="Name of the ChromaDB collection that stores attack embeddings.",
    )

    # ── Feature Extractors ────────────────────────────────────────────────────
    dino_model_name: str = Field(
        default="facebook/dinov2-with-registers-base",
        description=(
            "HuggingFace model ID for the visual encoder. Defaults to DINOv2 "
            "with registers, which suppresses high-norm artefact tokens and "
            "improves sensitivity to local visual edits."
        ),
    )
    sbert_model_name: str = Field(
        default="thenlper/gte-base",
        description=(
            "Sentence-Transformers / HuggingFace model ID for the text encoder. "
            "Defaults to gte-base, a stronger retrieval encoder than MiniLM."
        ),
    )

    # ── Reflector (Qwen2-VL) ──────────────────────────────────────────────────
    qwen_model_path: str = Field(
        default="Qwen/Qwen2-VL-2B-Instruct",
        description="HuggingFace model ID or local path for the Qwen2-VL-2B reflector.",
    )
    qwen_max_new_tokens: int = Field(
        default=512,
        description="Maximum new tokens the VLM reflector may generate.",
    )

    # ── FastAPI ───────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    log_level: str = Field(default="info")


# Singleton — import this everywhere
settings = Settings()
