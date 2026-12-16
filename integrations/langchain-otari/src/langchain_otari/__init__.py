"""LangChain integrations for the Otari gateway."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.base import LangSmithParams
from langchain_core.load.serializable import SerializedConstructor, SerializedNotImplemented
from langchain_openai import ChatOpenAI
from pydantic import model_validator

from ._config import DEFAULT_BASE_URL, gateway_settings
from .embeddings import OtariEmbeddings
from .profiles import OtariCatalog, OtariModel
from .rerank import OtariRerank
from .routing import routing_headers
from .tools import OtariWebFetch, OtariWebSearch

__all__ = [
    "DEFAULT_BASE_URL",
    "ChatOtari",
    "OtariCatalog",
    "OtariEmbeddings",
    "OtariModel",
    "OtariRerank",
    "OtariWebFetch",
    "OtariWebSearch",
    "routing_headers",
]


class ChatOtari(ChatOpenAI):
    """A chat model served through an Otari gateway, over its OpenAI-compatible API.

    `model` is any model the gateway routes: `provider:model` such as
    `openai:gpt-4o`, or the name of a routing policy or alias. Every other
    `ChatOpenAI` argument works unchanged.
    """

    @model_validator(mode="before")
    @classmethod
    def _otari_environment(cls, values: Any) -> Any:
        """Fill ``base_url`` and ``api_key`` from the Otari variables, before ChatOpenAI looks for its own."""
        if not isinstance(values, dict):
            return values
        values = gateway_settings(values)
        # Otari reports usage on streams; ChatOpenAI only asks for it from OpenAI itself.
        values.setdefault("stream_usage", True)
        return values

    @model_validator(mode="after")
    def _set_model_profile(self) -> ChatOtari:
        # Older langchain-openai versions infer profiles here without calling _resolve_model_profile.
        # An Otari alias can share an OpenAI model name.
        return self

    @property
    def _llm_type(self) -> str:
        """Identify the model as Otari's in callbacks and traces."""
        return "otari-chat"

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Name the variable a serialized model takes its key from."""
        return {"openai_api_key": "OTARI_API_KEY"}

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Return the namespace this class serializes under."""
        return ["langchain_otari"]

    def to_json(self) -> SerializedConstructor | SerializedNotImplemented:
        """Keep the Otari secret reference when LangChain merges parent secrets last."""
        serialized = super().to_json()
        if serialized["type"] == "constructor":
            for key in ("openai_api_key", "api_key"):
                if key in serialized["kwargs"]:
                    serialized["kwargs"][key] = {"lc": 1, "type": "secret", "id": ["OTARI_API_KEY"]}
        return serialized

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> LangSmithParams:
        params = super()._get_ls_params(stop=stop, **kwargs)
        params["ls_provider"] = "otari"
        return params
