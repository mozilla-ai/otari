"""Explicit discovery of models visible to an Otari API key."""

from __future__ import annotations

from urllib.parse import quote

import httpx
from langchain_core.language_models.model_profile import ModelProfile
from pydantic import BaseModel, ConfigDict, PositiveInt, SecretStr

from ._config import gateway_settings


class _Architecture(BaseModel):
    input_modalities: list[str] | None = None
    output_modalities: list[str] | None = None


class OtariModel(BaseModel):
    """A gateway catalog entry, including additional fields returned by the deployment."""

    model_config = ConfigDict(extra="allow", strict=True)

    id: str
    owned_by: str
    private_only: bool | None = None
    type: str | None = None
    context_window: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    supported_parameters: list[str] | None = None
    architecture: _Architecture | None = None

    @property
    def profile(self) -> ModelProfile:
        """Return only advertised chat capabilities. Missing flags can mean unknown."""
        profile: ModelProfile = {}
        # Otari owns aliases and policies, whose eventual target may change between calls.
        if self.private_only or self.owned_by == "otari" or self.type not in (None, "chat"):
            return profile
        if self.context_window is not None:
            profile["max_input_tokens"] = self.context_window
        if self.max_output_tokens is not None:
            profile["max_output_tokens"] = self.max_output_tokens
        parameters = self.supported_parameters or []
        if "tools" in parameters:
            profile["tool_calling"] = True
        if "tool_choice" in parameters:
            profile["tool_choice"] = True
        if "response_format" in parameters:
            profile["structured_output"] = True
        if "reasoning" in parameters:
            profile["reasoning_output"] = True
        if "temperature" in parameters:
            profile["temperature"] = True
        if self.architecture:
            inputs = self.architecture.input_modalities or []
            outputs = self.architecture.output_modalities or []
            if "text" in inputs:
                profile["text_inputs"] = True
            if "image" in inputs:
                profile["image_inputs"] = True
            if "audio" in inputs:
                profile["audio_inputs"] = True
            if "video" in inputs:
                profile["video_inputs"] = True
            if "pdf" in inputs:
                profile["pdf_inputs"] = True
            if "text" in outputs:
                profile["text_outputs"] = True
            if "image" in outputs:
                profile["image_outputs"] = True
            if "audio" in outputs:
                profile["audio_outputs"] = True
            if "video" in outputs:
                profile["video_outputs"] = True
        return profile


class _ModelList(BaseModel):
    data: list[OtariModel]


class OtariCatalog:
    """Read the gateway catalog on demand, using the same settings as ChatOtari."""

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None) -> None:
        options = {"base_url": base_url}
        if api_key is not None:
            options["api_key"] = api_key
        settings = gateway_settings(options)
        self._key = SecretStr(settings["api_key"])
        self._url = settings["base_url"].rstrip("/") + "/models"

    def _request(self, client: httpx.Client | httpx.AsyncClient, model: str | None = None) -> httpx.Request:
        url = self._url
        if model is not None:
            if not model.strip() or model in (".", ".."):
                raise ValueError("Expected a model ID or selector")
            url += "/" + quote(model, safe="")
        return client.build_request("GET", url, headers={"Authorization": f"Bearer {self._key.get_secret_value()}"})

    def list_models(self) -> list[OtariModel]:
        """List the models, aliases and policies visible to the key."""
        with httpx.Client() as client:
            response = client.send(self._request(client))
            return _ModelList.model_validate_json(response.raise_for_status().content).data

    async def alist_models(self) -> list[OtariModel]:
        """Asynchronously list the models, aliases and policies visible to the key."""
        async with httpx.AsyncClient() as client:
            response = await client.send(self._request(client))
            return _ModelList.model_validate_json(response.raise_for_status().content).data

    def get_model(self, model: str) -> OtariModel:
        """Look up one catalog ID, alias or provider selector."""
        with httpx.Client() as client:
            response = client.send(self._request(client, model))
            return OtariModel.model_validate_json(response.raise_for_status().content)

    async def aget_model(self, model: str) -> OtariModel:
        """Asynchronously look up one catalog ID, alias or provider selector."""
        async with httpx.AsyncClient() as client:
            response = await client.send(self._request(client, model))
            return OtariModel.model_validate_json(response.raise_for_status().content)
