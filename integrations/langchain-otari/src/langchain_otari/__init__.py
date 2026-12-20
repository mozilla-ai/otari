"""LangChain integrations for the Otari gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Annotated, Any
from uuid import UUID

from langchain_core.language_models import LangSmithParams, LanguageModelInput
from langchain_core.load.serializable import SerializedConstructor, SerializedNotImplemented
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import AfterValidator, ConfigDict, Field, TypeAdapter, model_validator

from ._config import DEFAULT_BASE_URL, model_settings
from ._metadata import ConversationId, Tags, record_cost, record_headers, request_headers
from .callbacks import OtariUsageCallbackHandler
from .embeddings import OtariEmbeddings
from .mcp import OtariMCPToolkit, _MCPTool
from .profiles import OtariCatalog, OtariModel
from .rerank import OtariRerank
from .retrieval import OtariSearchRetriever, OtariWebLoader
from .routing import routing_headers
from .tools import OtariWebFetch, OtariWebSearch

__all__ = [
    "DEFAULT_BASE_URL",
    "ChatOtari",
    "OtariCatalog",
    "OtariEmbeddings",
    "OtariMCPToolkit",
    "OtariModel",
    "OtariRerank",
    "OtariSearchRetriever",
    "OtariUsageCallbackHandler",
    "OtariWebFetch",
    "OtariWebLoader",
    "OtariWebSearch",
    "routing_headers",
]


def _server_id(value: str) -> str:
    return str(UUID(value))


_ServerIds = Annotated[list[Annotated[str, AfterValidator(_server_id)]], Field(max_length=50)]
_server_ids = TypeAdapter(_ServerIds)


class ChatOtari(ChatOpenAI):
    """A chat model served through an Otari gateway, over its OpenAI-compatible API.

    `model` is any model the gateway routes: `provider:model` such as
    `openai:gpt-4o`, or the name of a routing policy or alias. Set `conversation_id` to group
    calls in a session and `otari_tags` to attribute spend. Each can be
    replaced per call, independently of LangChain tracing tags and metadata.
    """

    model_config = ConfigDict(hide_input_in_errors=True)

    mcp_server_ids: _ServerIds | None = None
    conversation_id: ConversationId | None = None
    otari_tags: Tags | None = None

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[LanguageModelInput, AIMessage]:
        # LangChain's generic converter also dereferences literal JSON in MCP defaults and property maps.
        return super().bind_tools(
            [tool.as_openai_tool()["function"] if isinstance(tool, _MCPTool) else tool for tool in tools], **kwargs
        )

    def _get_request_payload(
        self, input_: LanguageModelInput, *, stop: list[str] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        servers = kwargs.pop("mcp_server_ids", self.mcp_server_ids)
        conversation = kwargs.pop("conversation_id", self.conversation_id)
        tags = kwargs.pop("otari_tags", self.otari_tags)
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        if servers is not None:
            if "mcp_server_ids" in (payload.get("extra_body") or {}):
                raise ValueError("Set mcp_server_ids directly or in extra_body, not both.")
            ids = _server_ids.validate_python(servers)
            payload["extra_body"] = {**(payload.get("extra_body") or {}), "mcp_server_ids": ids}
        headers = request_headers(conversation, tags, payload)
        if headers:
            extra = payload.get("extra_headers") or {}
            names = {name.lower() for name in headers}
            payload["extra_headers"] = {k: v for k, v in extra.items() if k.lower() not in names} | headers
        return payload

    def _stream_model(self, kwargs: dict[str, Any]) -> ChatOtari:
        # The OpenAI structured streaming helper cannot return raw headers.
        if "response_format" in kwargs or "response_format" in self.model_kwargs:
            return self
        return self._with_headers()

    def _with_headers(self) -> ChatOtari:
        # ChatOpenAI only exposes routing headers with raw headers enabled. Keep that setting local to the call.
        return self.model_copy(update={"include_response_headers": True})

    def _record_result(self, result: ChatResult) -> ChatResult:
        usage = (result.llm_output or {}).get("token_usage")
        for generation in result.generations:
            record_headers(generation, keep_headers=self.include_response_headers)
            record_cost(generation, usage)
        return result

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        return self._record_result(ChatOpenAI._generate(self._with_headers(), *args, **kwargs))

    async def _agenerate(self, *args: Any, **kwargs: Any) -> ChatResult:
        return self._record_result(await ChatOpenAI._agenerate(self._with_headers(), *args, **kwargs))

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict[str, Any], default_chunk_class: type, base_generation_info: dict[str, Any] | None
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        # ChatOpenAI drops usage extensions when it converts the terminal event to token counts.
        if generation is not None:
            usage = chunk.get("usage") or chunk.get("chunk", {}).get("usage")
            record_cost(generation, usage)
        return generation

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        for chunk in ChatOpenAI._stream(self._stream_model(kwargs), *args, **kwargs):
            record_headers(chunk, keep_headers=self.include_response_headers)
            yield chunk

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        async for chunk in ChatOpenAI._astream(self._stream_model(kwargs), *args, **kwargs):
            record_headers(chunk, keep_headers=self.include_response_headers)
            yield chunk

    @model_validator(mode="before")
    @classmethod
    def _otari_environment(cls, values: Any) -> Any:
        """Fill ``base_url`` and ``api_key`` from the Otari variables, before ChatOpenAI looks for its own."""
        if not isinstance(values, dict):
            return values
        values = model_settings(values, chat=True)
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
