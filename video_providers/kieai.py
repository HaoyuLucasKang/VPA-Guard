"""
video_providers.kieai
=====================
kie.ai provider. Supports two endpoint families:

  * Veo3     → /api/v1/veo/generate + /api/v1/veo/record-info
  * Market   → /api/v1/jobs/createTask + /api/v1/jobs/recordInfo
               (Kling, Hailuo, Wan, …)

Image-to-video models on kie.ai require a file *URL* (not base64), so we
first call /api/file-base64-upload to turn the pipeline's base64 image into
a publicly reachable URL.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

import httpx
from loguru import logger

from config import settings
from video_providers.base import VideoProvider, VideoResult


# Model → (family, image-field, builder-method-name)
_VEO3_MODELS = {"veo3", "veo3_fast", "veo3_lite"}


class KieAiProvider(VideoProvider):
    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        poll_interval: float | None = None,
    ) -> None:
        self.api_key = (api_key or settings.kieai_api_key).strip()
        self.api_base = (api_base or settings.kieai_api_base).rstrip("/")
        self.upload_base = settings.kieai_upload_base.rstrip("/")
        self.model = model or settings.kieai_model
        self._timeout = timeout if timeout is not None else settings.video_api_timeout
        self.poll_interval = (
            poll_interval if poll_interval is not None else settings.kieai_poll_interval
        )
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        # Endpoint URLs
        self._upload_url = f"{self.upload_base}/api/file-base64-upload"
        self._veo_create_url = f"{self.api_base}/api/v1/veo/generate"
        self._veo_info_url = f"{self.api_base}/api/v1/veo/record-info"
        self._market_create_url = f"{self.api_base}/api/v1/jobs/createTask"
        self._market_info_url = f"{self.api_base}/api/v1/jobs/recordInfo"

        if not self.api_key:
            logger.warning("[KieAiProvider] API key is empty. Set KIEAI_API_KEY.")

    # ── Public API ───────────────────────────────────────────────────────────

    async def submit(self, prompt: str, image_b64: str) -> VideoResult:
        if not self.api_key:
            raise RuntimeError("kie.ai API key is empty. Set KIEAI_API_KEY.")

        family, needs_image = self._route(self.model)
        logger.info(
            f"[KieAiProvider] model={self.model} family={family} "
            f"needs_image={needs_image}"
        )

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            image_url: str | None = None
            upload_data: dict[str, Any] | None = None
            if needs_image:
                image_url, upload_data = await self._upload_image_b64(client, image_b64)
                logger.info(f"[KieAiProvider] Uploaded image → {image_url}")

            if family == "veo":
                payload = self._veo_payload(prompt, image_url)
                task_id, create_data = await self._create(
                    client, self._veo_create_url, payload
                )
                video_url, poll_data = await self._poll_veo(client, task_id)
            else:  # market
                payload = self._market_payload(prompt, image_url)
                task_id, create_data = await self._create(
                    client, self._market_create_url, payload
                )
                video_url, poll_data = await self._poll_market(client, task_id)

        raw = {
            "upload": upload_data,
            "create": create_data,
            "poll": poll_data,
        }
        logger.info(f"[KieAiProvider] Video ready: {video_url}")
        return VideoResult(video_url=video_url, raw_response=raw)

    # ── Routing ──────────────────────────────────────────────────────────────

    @staticmethod
    def _route(model: str) -> tuple[str, bool]:
        """Return (family, needs_image_upload) for a model string."""
        if model in _VEO3_MODELS:
            # Veo3 accepts text-only as well, but we always pass the image
            # through since the pipeline always has one.
            return "veo", True
        if model == "kling-2.6/text-to-video":
            return "market", False
        # All other Market models we support are image-to-video
        return "market", True

    # ── Image upload ─────────────────────────────────────────────────────────

    async def _upload_image_b64(
        self, client: httpx.AsyncClient, image_b64: str
    ) -> tuple[str, dict[str, Any]]:
        filename = f"{uuid.uuid4().hex}.jpg"
        body = {
            "base64Data": image_b64 if image_b64.startswith("data:") else f"data:image/jpeg;base64,{image_b64}",
            "uploadPath": settings.kieai_upload_path,
            "fileName": filename,
        }
        response = await client.post(self._upload_url, json=body, headers=self._headers)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        url = (data.get("data") or {}).get("downloadUrl", "")
        if not url:
            raise RuntimeError(f"kie.ai upload response missing downloadUrl: {data}")
        return url, data

    # ── Task submission ─────────────────────────────────────────────────────

    async def _create(
        self,
        client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
    ) -> tuple[str, dict[str, Any]]:
        logger.info(f"[KieAiProvider] POST {url}")
        response = await client.post(url, json=payload, headers=self._headers)
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        task_id = (data.get("data") or {}).get("taskId", "")
        if not task_id:
            raise RuntimeError(f"kie.ai create response missing taskId: {data}")
        logger.info(f"[KieAiProvider] Task submitted: {task_id}")
        return task_id, data

    # ── Payload builders ────────────────────────────────────────────────────

    def _veo_payload(self, prompt: str, image_url: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "aspect_ratio": settings.kieai_aspect_ratio,
            "resolution": settings.kieai_resolution,
        }
        if image_url:
            payload["imageUrls"] = [image_url]
            payload["generationType"] = settings.kieai_veo_generation_type
        else:
            payload["generationType"] = "TEXT_2_VIDEO"
        return payload

    def _market_payload(self, prompt: str, image_url: str | None) -> dict[str, Any]:
        inp = self._market_input(prompt, image_url)
        return {"model": self.model, "input": inp}

    def _market_input(self, prompt: str, image_url: str | None) -> dict[str, Any]:
        m = self.model
        if m == "kling-2.6/image-to-video":
            if not image_url:
                raise RuntimeError("kling image-to-video requires an image.")
            return {
                "prompt": prompt,
                "image_urls": [image_url],
                "sound": settings.kieai_sound,
                "duration": str(settings.kieai_duration),
            }
        if m == "kling-2.6/text-to-video":
            return {
                "prompt": prompt,
                "sound": settings.kieai_sound,
                "aspect_ratio": settings.kieai_aspect_ratio,
                "duration": str(settings.kieai_duration),
            }
        if m == "hailuo/02-image-to-video-pro":
            if not image_url:
                raise RuntimeError("hailuo image-to-video-pro requires an image.")
            return {"prompt": prompt, "image_url": image_url}
        if m == "hailuo/2-3-image-to-video-pro":
            if not image_url:
                raise RuntimeError("hailuo 2.3 image-to-video-pro requires an image.")
            return {
                "prompt": prompt,
                "image_url": image_url,
                "duration": str(settings.kieai_duration),
                "resolution": settings.kieai_resolution.upper(),
            }
        if m == "wan/2-7-image-to-video":
            if not image_url:
                raise RuntimeError("wan image-to-video requires an image.")
            return {
                "prompt": prompt,
                "first_frame_url": image_url,
                "resolution": settings.kieai_resolution,
                "duration": int(settings.kieai_duration),
            }
        raise RuntimeError(
            f"KieAiProvider: unknown market model '{m}'. "
            f"Add its payload schema in video_providers/kieai.py::_market_input."
        )

    # ── Polling ──────────────────────────────────────────────────────────────

    async def _poll_veo(
        self, client: httpx.AsyncClient, task_id: str
    ) -> tuple[str, dict[str, Any]]:
        deadline = asyncio.get_running_loop().time() + self._timeout
        while True:
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(
                    f"kie.ai Veo3 task timed out after {self._timeout:.0f}s: {task_id}"
                )
            await asyncio.sleep(self.poll_interval)
            response = await client.get(
                self._veo_info_url, params={"taskId": task_id}, headers=self._headers
            )
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            d = data.get("data") or {}
            flag = d.get("successFlag")
            logger.info(f"[KieAiProvider] veo task {task_id} successFlag={flag}")
            if flag == 1:
                resp = d.get("response") or {}
                urls = resp.get("fullResultUrls") or resp.get("resultUrls") or []
                if not urls:
                    raise RuntimeError(f"Veo3 response missing result URL: {data}")
                return urls[0], data
            if flag in (2, 3):
                err = d.get("errorMessage") or d.get("errorCode") or data
                raise RuntimeError(f"kie.ai Veo3 generation failed: {err}")

    async def _poll_market(
        self, client: httpx.AsyncClient, task_id: str
    ) -> tuple[str, dict[str, Any]]:
        deadline = asyncio.get_running_loop().time() + self._timeout
        while True:
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(
                    f"kie.ai Market task timed out after {self._timeout:.0f}s: {task_id}"
                )
            await asyncio.sleep(self.poll_interval)
            response = await client.get(
                self._market_info_url,
                params={"taskId": task_id},
                headers=self._headers,
            )
            response.raise_for_status()
            data: dict[str, Any] = response.json()
            d = data.get("data") or {}
            state = d.get("state", "")
            logger.info(f"[KieAiProvider] market task {task_id} state={state}")
            if state == "success":
                result_json = d.get("resultJson") or "{}"
                try:
                    parsed = json.loads(result_json) if isinstance(result_json, str) else result_json
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"kie.ai resultJson not parseable: {result_json!r}"
                    ) from exc
                urls = parsed.get("resultUrls") or []
                if not urls:
                    raise RuntimeError(f"kie.ai Market result missing resultUrls: {parsed}")
                return urls[0], data
            if state == "fail":
                err = d.get("failMsg") or d.get("msg") or data
                raise RuntimeError(f"kie.ai Market generation failed: {err}")
