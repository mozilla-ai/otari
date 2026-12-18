"""Optional middleware for LangChain create_agent model calls."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import HumanMessage
from openai import PermissionDeniedError
from pydantic import BaseModel, ConfigDict, Field

from . import ChatOtari, routing_headers
from ._metadata import ConversationId, Tags


class OtariContext(BaseModel):
    """Application-supplied attribution and routing for one agent invocation."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    user: str | None = Field(default=None, pattern=r"\S")
    conversation_id: ConversationId | None = None
    otari_tags: Tags | None = None
    router: Literal["off"] | None = None
    region: Literal["us", "eu"] | None = None


class OtariBudgetExceeded(RuntimeError):
    """The gateway rejected a request under a spend cap."""

    def __init__(self, scope: str | None, retry_after: str | None) -> None:
        super().__init__("Otari budget exceeded")
        self.scope = scope
        self.retry_after = retry_after


class OtariGuardrailViolation(RuntimeError):
    """An Otari guardrail refused the request or response."""


class OtariModerationBlocked(RuntimeError):
    """The application denied disclosure or the moderation model flagged a human message."""


@contextmanager
def _gateway_errors() -> Iterator[None]:
    try:
        yield
    except PermissionDeniedError as exc:
        headers = exc.response.headers
        code = headers.get("Otari-Error-Code")
        if code == "budget_exceeded":
            raise OtariBudgetExceeded(headers.get("Otari-Budget-Scope"), headers.get("Retry-After")) from exc
        if code == "guardrail_violation":
            raise OtariGuardrailViolation("Otari guardrail violation") from exc
        raise


def _chat(request: ModelRequest) -> ChatOtari:
    if not isinstance(request.model, ChatOtari):
        raise TypeError("Otari middleware requires ChatOtari")
    return request.model


def _attributed(request: ModelRequest) -> ModelRequest:
    model = _chat(request)
    context = request.runtime.context
    if not isinstance(context, OtariContext):
        raise TypeError("Pass a trusted OtariContext as the agent context")
    settings = request.model_settings.copy()
    extra = settings.get("extra_body", model.extra_body) or {}
    if context.user is not None:
        if "user" in extra:
            raise ValueError("extra_body.user conflicts with OtariContext.user")
        settings["user"] = context.user
    if context.conversation_id is not None:
        settings["conversation_id"] = context.conversation_id
    if context.otari_tags is not None:
        metadata = extra.get("metadata", settings.get("metadata", model.model_kwargs.get("metadata"))) or {}
        nested = metadata.get("spend_logs_metadata") or {}
        if context.otari_tags.keys() & (metadata.keys() | nested.keys()):
            raise ValueError("Request metadata conflicts with OtariContext.otari_tags")
        settings["otari_tags"] = context.otari_tags
    headers = routing_headers(router=context.router, region=context.region)
    reserved = {name.lower() for name in headers}
    if context.conversation_id is not None:
        reserved.add("otari-conversation-id")
    if context.otari_tags is not None:
        reserved.add("otari-tags")
    if any(key.lower() in reserved for key in model.default_headers or {}):
        raise ValueError("A default header conflicts with OtariContext")
    if reserved:
        existing = settings.get("extra_headers", model.model_kwargs.get("extra_headers")) or {}
        settings["extra_headers"] = {k: v for k, v in existing.items() if k.lower() not in reserved} | headers
    return request.override(model_settings=settings)


class OtariMiddleware(AgentMiddleware):
    """Apply trusted context on every model step and surface gateway refusals."""

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        with _gateway_errors():
            return handler(_attributed(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        with _gateway_errors():
            return await handler(_attributed(request))


def _check_results(response: Any, count: int) -> None:
    results = response.get("results") if isinstance(response, dict) else None
    if (
        not isinstance(results, list)
        or len(results) != count
        or any(not isinstance(item, dict) or not isinstance(item.get("flagged"), bool) for item in results)
    ):
        raise ValueError("Invalid Otari moderation response")
    if any(item["flagged"] for item in results):
        raise OtariModerationBlocked("Otari moderation flagged a human message")


def _moderation_headers(request: ModelRequest) -> dict[str, str]:
    model = _chat(request)
    extra = request.model_settings.get("extra_headers", model.model_kwargs.get("extra_headers")) or {}
    # The first billable request can assign the end user's budget permanently.
    name = "otari-end-user-budget"
    budgets = {k: v for k, v in extra.items() if k.lower() == name}
    if len(budgets) > 1 or (budgets and any(k.lower() == name for k in model.default_headers or {})):
        raise ValueError("Conflicting Otari end-user budget headers")
    return budgets


class OtariModerationMiddleware(AgentMiddleware):
    """Check all plain-text human messages before each ChatOtari call."""

    def __init__(self, *, model: str, authorize: Callable[[str, tuple[str, ...], OtariContext | None], bool]) -> None:
        if not model.strip():
            raise ValueError("A moderation model is required")
        self.model = model
        self.authorize = authorize

    def _prepare(self, request: ModelRequest) -> tuple[ModelRequest, dict[str, Any]]:
        texts = [message.content for message in request.messages if isinstance(message, HumanMessage)]
        if not texts or not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError("Otari moderation requires nonempty plain-text human messages")
        body: dict[str, Any] = {"model": self.model, "input": texts}
        context = request.runtime.context
        if context is not None and not isinstance(context, OtariContext):
            raise TypeError("Pass a trusted OtariContext as the agent context")
        # Chat guardrails run after this separate provider call.
        if self.authorize(body["model"], tuple(texts), context) is not True:
            raise OtariModerationBlocked("Application policy denied moderation disclosure")
        model = _chat(request)
        settings = request.model_settings
        extra = settings.get("extra_body", model.extra_body) or {}
        if context is not None and context.user is not None:
            if "user" in extra:
                raise ValueError("extra_body.user conflicts with OtariContext.user")
            user = context.user
            request = request.override(model_settings={**settings, "user": user})
        else:
            user = extra.get("user", settings.get("user", model.model_kwargs.get("user")))
        if user is not None:
            body["user"] = user
        return request, body

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        client = _chat(request).root_client
        request, body = self._prepare(request)
        with _gateway_errors():
            response = client.post(
                "/moderations", body=body, cast_to=object, options={"headers": _moderation_headers(request)}
            )
        _check_results(response, len(body["input"]))
        return handler(request)

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        client = _chat(request).root_async_client
        request, body = self._prepare(request)
        with _gateway_errors():
            response = await client.post(
                "/moderations", body=body, cast_to=object, options={"headers": _moderation_headers(request)}
            )
        _check_results(response, len(body["input"]))
        return await handler(request)
