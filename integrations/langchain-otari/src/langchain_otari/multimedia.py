"""Image and speech tools and an audio document loader for Otari."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Iterator
from typing import ClassVar, Literal

import httpx
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, ConfigDict, Field

from ._config import _GatewayEndpoint

_MIB = 1024 * 1024
_Upload = tuple[str, bytes, str]


class _Media(_GatewayEndpoint):
    model_config = ConfigDict(hide_input_in_errors=True, extra="forbid")
    model: str = Field(min_length=1)
    timeout: float = Field(default=120.0, gt=0, allow_inf_nan=False, strict=True)
    _limit: ClassVar[int]
    _content_type: ClassVar[str] = "application/json"

    def _media_request(self, fields: dict[str, str], files: dict[str, _Upload] | None = None) -> httpx.Request:
        body = {"model": self.model, **fields}
        headers = {"Authorization": f"Bearer {self.api_key.get_secret_value()}", "Accept-Encoding": "identity"}
        if self.user is not None:
            body["user"] = self.user
        if self.end_user_budget_id is not None:
            headers["Otari-End-User-Budget"] = self.end_user_budget_id
        return httpx.Request(
            "POST",
            f"{self.base_url.rstrip('/')}/{self._endpoint}",
            headers=headers,
            extensions={"timeout": httpx.Timeout(self.timeout).as_dict()},
            json=None if files else body,
            data=body if files else None,
            files=files,
        )

    def _check(self, response: httpx.Response) -> None:
        if not response.is_success:
            raise ValueError(f"Otari {self._endpoint} failed (HTTP {response.status_code}).")
        if (
            response.headers.get("content-type", "").split(";")[0].strip().lower() != self._content_type
            or response.headers.get("content-encoding", "identity").lower() != "identity"
        ):
            raise ValueError(f"Invalid Otari {self._endpoint} response.")

    def _append(self, data: bytearray, chunk: bytes) -> None:
        if len(data) + len(chunk) > self._limit:
            raise ValueError(f"Otari {self._endpoint} response too large.")
        data.extend(chunk)

    def _send(self, request: httpx.Request) -> bytearray:
        data = bytearray()
        with httpx.Client() as client:
            request.headers["User-Agent"] = client.headers["User-Agent"]
            response = client.send(request, stream=True)
            try:
                self._check(response)
                for chunk in response.iter_bytes():
                    self._append(data, chunk)
            finally:
                response.close()
        return data

    async def _asend(self, request: httpx.Request) -> bytearray:
        data = bytearray()
        async with httpx.AsyncClient() as client:
            request.headers["User-Agent"] = client.headers["User-Agent"]
            response = await client.send(request, stream=True)
            try:
                self._check(response)
                async for chunk in response.aiter_bytes():
                    self._append(data, chunk)
            finally:
                await response.aclose()
        return data


class _Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1, max_length=32000)


class _Text(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4096)


class _MediaTool(_Media, BaseTool):
    response_format: Literal["content_and_artifact"] = "content_and_artifact"
    handle_tool_error: bool = True

    def _build(self, *args: str, **kwargs: str) -> httpx.Request:
        raise NotImplementedError

    def _result(self, data: bytearray) -> tuple[str, bytes]:
        raise NotImplementedError

    def _run(self, *args: str, **kwargs: str) -> tuple[str, bytes]:
        try:
            return self._result(self._send(self._build(*args, **kwargs)))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ToolException(f"Otari {self._endpoint} failed.") from None

    async def _arun(self, *args: str, **kwargs: str) -> tuple[str, bytes]:
        try:
            return self._result(await self._asend(self._build(*args, **kwargs)))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ToolException(f"Otari {self._endpoint} failed.") from None


class _Image(BaseModel):
    b64_json: str = Field(min_length=1)


class _Images(BaseModel):
    data: list[_Image] = Field(min_length=1, max_length=1)


class _ImageTool(_MediaTool):
    args_schema: type[BaseModel] = Field(default=_Prompt, exclude=True)
    _limit = 32 * _MIB

    def _result(self, data: bytearray) -> tuple[str, bytes]:
        encoded = _Images.model_validate_json(data).data[0].b64_json
        return "Image ready.", base64.b64decode(encoded, validate=True)


class OtariImageGeneration(_ImageTool):
    """Generate one image and return its bytes as a tool artifact."""

    name: str = "otari_image_generation"
    description: str = "Generate an image from a descriptive prompt."
    _endpoint = "images/generations"

    def _build(self, prompt: str) -> httpx.Request:
        return self._media_request({"prompt": prompt, "response_format": "b64_json"})


class OtariImageEdit(_ImageTool):
    """Edit a PNG supplied by the application."""

    name: str = "otari_image_edit"
    description: str = "Edit the supplied image according to a prompt."
    image: bytes = Field(strict=True, min_length=1, max_length=50 * _MIB, repr=False, exclude=True)
    _endpoint = "images/edits"

    def _build(self, prompt: str) -> httpx.Request:
        return self._media_request(
            {"prompt": prompt, "response_format": "b64_json"}, {"image": ("image.png", self.image, "image/png")}
        )


class OtariTextToSpeech(_MediaTool):
    """Synthesize MP3 audio and return its bytes as a tool artifact."""

    name: str = "otari_text_to_speech"
    description: str = "Read the supplied text aloud."
    args_schema: type[BaseModel] = Field(default=_Text, exclude=True)
    voice: str = Field(min_length=1)
    _endpoint = "audio/speech"
    _content_type = "audio/mpeg"
    _limit = 25 * _MIB

    def _build(self, text: str) -> httpx.Request:
        return self._media_request({"input": text, "voice": self.voice, "response_format": "mp3"})

    def _result(self, data: bytearray) -> tuple[str, bytes]:
        if not data:
            raise ValueError("Empty audio.")
        return "Speech ready.", bytes(data)


class _Transcript(BaseModel):
    text: str


class OtariAudioTranscriptionLoader(_Media, BaseLoader):
    """Transcribe application-supplied audio into a single document."""

    audio: bytes = Field(strict=True, min_length=1, max_length=25 * _MIB, repr=False, exclude=True)
    audio_format: Literal["mp3", "wav", "flac", "m4a", "webm", "ogg"] = "mp3"
    _endpoint = "audio/transcriptions"
    _limit = 4 * _MIB

    def _build(self) -> httpx.Request:
        return self._media_request(
            {"response_format": "json"},
            {"file": (f"audio.{self.audio_format}", self.audio, "application/octet-stream")},
        )

    def lazy_load(self) -> Iterator[Document]:
        try:
            transcript = _Transcript.model_validate_json(self._send(self._build()))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ValueError("Otari audio transcription failed.") from None
        yield Document(page_content=transcript.text, metadata={"model": self.model})

    async def alazy_load(self) -> AsyncIterator[Document]:
        try:
            transcript = _Transcript.model_validate_json(await self._asend(self._build()))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ValueError("Otari audio transcription failed.") from None
        yield Document(page_content=transcript.text, metadata={"model": self.model})
