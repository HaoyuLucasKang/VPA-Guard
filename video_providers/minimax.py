"""
video_providers.minimax
=======================
MiniMax Hailuo-02 provider.

Two-stage workflow:
    POST /v1/video_generation          → task_id
    GET  /v1/query/video_generation    → poll until Success / Fail
    GET  /v1/files/retrieve            → download_url
"""

from __future__ import annotations

import asyncio
from urllib.parse import urljoin

import httpx
from loguru import logger

from config import settings
from video_providers.base import VideoProvider, VideoResult


class MiniMaxProvider(VideoProvider):
    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        model: str | None = None,
        duration: int | None = None,
        resolution: str | None = None,
        poll_interval: float | None = None,
    ) -> None:
        self.api_url = api_url or settings.video_api_url
        self.base_url = self.api_url.rsplit("/v1/", 1)[0]
        self.query_url = urljoin(f"{self.base_url}/", "v1/query/video_generation")
        self.retrieve_url = urljoin(f"{self.base_url}/", "v1/files/retrieve")
        self.api_key = (api_key or settings.minimax_api_key or settings.video_api_key).strip()
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self._timeout = timeout if timeout is not None else settings.video_api_timeout
        self.model = model or settings.minimax_model
        self.duration = duration if duration is not None else settings.minimax_duration
        self.resolution = resolution or settings.minimax_resolution
        self.poll_interval = (
            poll_interval if poll_interval is not None else settings.minimax_poll_interval
        )

        if not self.api_key:
            logger.warning("[MiniMaxProvider] API key is empty. Set MINIMAX_API_KEY.")

    async def submit(self, prompt: str, image_b64: str) -> VideoResult:
        if not self.api_key:
            raise RuntimeError("MiniMax API key is empty. Set MINIMAX_API_KEY.")

        payload = {
            "model": self.model,
            "prompt": prompt,
            "first_frame_image": self._as_data_url(image_b64),
            "duration": self.duration,
            "resolution": self.resolution,
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            logger.info(
                f"[MiniMaxProvider] Creating task "
                f"(model={self.model}, duration={self.duration}, resolution={self.resolution})"
            )
            create_response = await client.post(
                self.api_url, json=payload, headers=self._headers
            )
            create_response.raise_for_status()
            create_data: dict = create_response.json()
            task_id: str = create_data["task_id"]
            logger.info(f"[MiniMaxProvider] Task submitted: {task_id}")

            status_data = await self._poll_task(client, task_id)
            file_id: str = status_data["file_id"]
            video_url, retrieve_data = await self._retrieve_file(client, file_id)

        raw = {"create": create_data, "status": status_data, "retrieve": retrieve_data}
        logger.info(f"[MiniMaxProvider] Video ready: {video_url}")
        return VideoResult(video_url=video_url, raw_response=raw)

    async def _poll_task(self, client: httpx.AsyncClient, task_id: str) -> dict:
        deadline = asyncio.get_running_loop().time() + self._timeout
        while True:
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(
                    f"MiniMax video task timed out after {self._timeout:.0f}s: {task_id}"
                )
            await asyncio.sleep(self.poll_interval)
            response = await client.get(
                self.query_url, params={"task_id": task_id}, headers=self._headers
            )
            response.raise_for_status()
            data: dict = response.json()
            status = data.get("status", "")
            logger.info(f"[MiniMaxProvider] Task {task_id} status: {status}")
            if status == "Success":
                return data
            if status == "Fail":
                message = data.get("error_message") or data.get("message") or data
                raise RuntimeError(f"MiniMax video generation failed: {message}")

    async def _retrieve_file(
        self, client: httpx.AsyncClient, file_id: str
    ) -> tuple[str, dict]:
        response = await client.get(
            self.retrieve_url, params={"file_id": file_id}, headers=self._headers
        )
        response.raise_for_status()
        data: dict = response.json()
        download_url = data.get("file", {}).get("download_url", "")
        if not download_url:
            raise RuntimeError(f"MiniMax file response missing download_url: {data}")
        return download_url, data

    @staticmethod
    def _as_data_url(image_b64: str) -> str:
        if image_b64.startswith("data:image/"):
            return image_b64
        return f"data:image/jpeg;base64,{image_b64}"
