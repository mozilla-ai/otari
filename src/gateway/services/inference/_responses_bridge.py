"""A request needing server-side state, an unsupported hosted tool or an item with no chat
equivalent is refused with UnsupportedParameterError.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import UnsupportedParameterError
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk
from any_llm.types.responses import Response, ResponseStreamEvent
from openai.types.responses import (
    ResponseCompletedEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseFunctionCallArgumentsDeltaEvent,
    ResponseFunctionCallArgumentsDoneEvent,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseReasoningTextDeltaEvent,
    ResponseReasoningTextDoneEvent,
    ResponseRefusalDeltaEvent,
    ResponseRefusalDoneEvent,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
)
from pydantic import BaseModel, TypeAdapter

from gateway.core.usage import provider_web_searches_of, reported_cache_read_tokens_of
from gateway.log_config import logger
from gateway.services.inference._upstream_errors import (
    upstream_body_message,
    upstream_exception_chain,
    upstream_exception_shape,
)
from gateway.services.inference._upstream_user import END_USER_OVERRIDES_FIELD, chat_user_fields, end_user_fields
from gateway.services.providers import acompletion, recording_dropped_hints
from gateway.services.tools import is_anthropic_web_search_tool
from gateway.streaming import IncompleteStreamError, leave_cut_round

if TYPE_CHECKING:
    from gateway.services.traces import NativeToolCapture

_SHARED_FIELDS = frozenset(
    {
        "api_key",
        "api_base",
        "client_args",
        "timeout",
        "temperature",
        "top_p",
        "parallel_tool_calls",
        "presence_penalty",
        "frequency_penalty",
        "user",
        "service_tier",
        "prompt_cache_key",
        "extra_body",
        "extra_headers",
        "response_format",
    }
)

_TRANSLATED_FIELDS = frozenset(
    {
        "model",
        "provider",
        "input_data",
        "instructions",
        "tools",
        "tool_choice",
        "max_output_tokens",
        "reasoning",
        "text",
        "stream",
        "safety_identifier",
        END_USER_OVERRIDES_FIELD,
    }
)

_REFUSED_FIELDS = ("previous_response_id", "conversation", "background", "context_management", "prompt")

# Marks a reasoning item as gateway-made so a client echoing the turn back is not taken for echoing
# a provider's own item.
_REASONING_ID_STEM = "otari_rs"
REASONING_ITEM_ID_PREFIX = f"{_REASONING_ID_STEM}_"

# 405 and 501 say the route is absent; a 404 also answers an unknown model or stored item, so one
# naming either is not a missing route.
_RESPONSES_ROUTE_MISSING = frozenset({404, 405, 501})
_NOT_A_MISSING_ROUTE = re.compile(r"\b(item|model)\b", re.IGNORECASE)

# The refusal must be about the model, so a refused field ("temperature is not supported by
# Responses API") does not match.
_UNSUPPORTED = r"(?:not\s+supported|unsupported|not\s+available|unavailable)"
_RESPONSES_API = r"(?:the\s+)?(?:/v\d+/)?responses\s+(?:api|endpoint)\b"
# When the refusal ends on the model only its id may follow, so "not supported with model features
# like tools" is a refused feature.
_MODEL_LAST = r"model(?:\s+[^\s,;]+?)?(?=\s*(?:[.!?;,:)'\"]|$))"
_NO_RESPONSES_FOR_MODEL = re.compile(
    rf"\bmodel(?:\s+\S+){{0,3}}?\s+(?:(?:does\s+not|doesn[’']t)\s+support\s+{_RESPONSES_API}"
    rf"|is\s+{_UNSUPPORTED}\s+(?:on|by|for|in|with|via)\s+{_RESPONSES_API})"
    rf"|(?<!\w){_RESPONSES_API}\s+(?:is\s+)?{_UNSUPPORTED}\s+(?:for|with|by|on)\s+(?:(?:this|the)\s+)?{_MODEL_LAST}",
    re.IGNORECASE,
)
_NAMES_A_REQUEST_FIELD = re.compile(r"\b(?:parameter|field)\b", re.IGNORECASE)

_RESPONSES_ONLY_EXTRA_BODY = ("input", "client_metadata")

_BRIDGE_NOTE = "This provider has no Responses API, so the gateway serves the request as a chat completion."

# Clients sending store: true (Vercel AI SDK) replay a prior turn as item_reference ids; the bridge
# keeps minted items per process to resolve them.
_MINTED_ITEMS_MAX = 2048
_minted_items: OrderedDict[str, dict[str, Any]] = OrderedDict()

_TEXT_PART_TYPES = frozenset({"input_text", "output_text", "text"})

_STREAM_EVENTS: dict[str, type[BaseModel]] = {
    "response.created": ResponseCreatedEvent,
    "response.in_progress": ResponseInProgressEvent,
    "response.completed": ResponseCompletedEvent,
    "response.incomplete": ResponseIncompleteEvent,
    "response.output_item.added": ResponseOutputItemAddedEvent,
    "response.output_item.done": ResponseOutputItemDoneEvent,
    "response.content_part.added": ResponseContentPartAddedEvent,
    "response.content_part.done": ResponseContentPartDoneEvent,
    "response.output_text.delta": ResponseTextDeltaEvent,
    "response.output_text.done": ResponseTextDoneEvent,
    "response.refusal.delta": ResponseRefusalDeltaEvent,
    "response.refusal.done": ResponseRefusalDoneEvent,
    "response.reasoning_text.delta": ResponseReasoningTextDeltaEvent,
    "response.reasoning_text.done": ResponseReasoningTextDoneEvent,
    "response.function_call_arguments.delta": ResponseFunctionCallArgumentsDeltaEvent,
    "response.function_call_arguments.done": ResponseFunctionCallArgumentsDoneEvent,
}


def uses_chat_completions_bridge(provider: str | LLMProvider | None) -> bool:
    """A provider any-llm cannot load answers False, leaving the native call to report the failure."""
    if provider is None:
        return False
    try:
        provider_class = AnyLLM.get_provider_class(LLMProvider(provider))
    except (ValueError, ImportError):
        return False
    return not getattr(provider_class, "SUPPORTS_RESPONSES", False) and bool(
        getattr(provider_class, "SUPPORTS_COMPLETION", False)
    )


_SAFETY_IDENTIFIER = frozenset({LLMProvider.OPENAI, LLMProvider.AZUREOPENAI})


def responses_user_fields(
    provider: str | LLMProvider | None,
    identifier: str,
    *,
    model: str | None = None,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    if uses_chat_completions_bridge(provider):
        # The operator's override travels with the chat field; dropping it would send the provider's
        # default field.
        return {"safety_identifier": identifier, **({END_USER_OVERRIDES_FIELD: overrides} if overrides else {})}
    try:
        resolved = LLMProvider(provider) if provider is not None else None
    except ValueError:
        return {}
    if resolved not in _SAFETY_IDENTIFIER:
        return {}
    return end_user_fields(resolved, model, identifier, overrides=overrides)


def serves_responses(provider: str | LLMProvider) -> bool:
    provider_class = AnyLLM.get_provider_class(LLMProvider(provider))
    return bool(
        getattr(provider_class, "SUPPORTS_RESPONSES", False) or getattr(provider_class, "SUPPORTS_COMPLETION", False)
    )


def _lacks_responses_route(kwargs: dict[str, Any], exc: BaseException) -> bool:
    """Only a caller-chosen api_base qualifies: the vendor's own endpoint has the API, so a 404
    there is about the request.
    """
    status_code = upstream_exception_shape(exc)[1]
    if not kwargs.get("api_base") or status_code not in _RESPONSES_ROUTE_MISSING:
        return False
    if status_code == 404 and any(_NOT_A_MISSING_ROUTE.search(text) for text in _error_texts(exc)):
        return False
    return _supports_completion(kwargs.get("provider"))


def _error_texts(exc: BaseException) -> list[str]:
    """The SDK error frames the body's message and drops a detail, so the body is read too; texts
    are kept apart so a pattern cannot span them.
    """
    texts: list[str] = []
    for current in upstream_exception_chain(exc):
        body = getattr(current, "body", None)
        detail = body.get("detail") if isinstance(body, Mapping) else None
        candidates = (getattr(current, "message", None), str(current), upstream_body_message(current), detail)
        texts.extend(text for text in candidates if isinstance(text, str) and text)
    return texts


def _error_param(exc: BaseException) -> str | None:
    for current in upstream_exception_chain(exc):
        param = getattr(current, "param", None)
        if isinstance(param, str) and param:
            return param
    return None


def _refuses_model_on_responses(exc: BaseException) -> bool:
    """Only a 400 naming no request field matches, so a genuine bad request is never repeated as a
    second upstream call.
    """
    if upstream_exception_shape(exc)[1] != 400 or _error_param(exc) not in (None, "model"):
        return False
    texts = _error_texts(exc)
    return any(_NO_RESPONSES_FOR_MODEL.search(text) for text in texts) and not any(
        _NAMES_A_REQUEST_FIELD.search(text) for text in texts
    )


def _refuses_model(kwargs: dict[str, Any], exc: BaseException) -> bool:
    return _refuses_model_on_responses(exc) and _supports_completion(kwargs.get("provider"))


def _supports_completion(provider: Any) -> bool:
    try:
        provider_class = AnyLLM.get_provider_class(LLMProvider(provider))
    except (ValueError, ImportError):
        return False
    return bool(getattr(provider_class, "SUPPORTS_COMPLETION", False))


async def call_responses(
    native: Callable[..., Awaitable[Any]], kwargs: dict[str, Any], *, native_capture: NativeToolCapture | None = None
) -> Any:
    """A 404, 405 or 501 from a custom api_base is served through the bridge; an untranslatable
    request re-raises the original error.
    """
    options = {"native_capture": native_capture} if native_capture is not None else {}
    if uses_chat_completions_bridge(kwargs.get("provider")):
        return await aresponses_via_chat_completions(**kwargs, **options)
    try:
        result = await native(**kwargs)
        if kwargs.get("stream") and _is_otari_provider(kwargs.get("provider")):
            return _typed_stream_events(result)
        return result
    except Exception as exc:
        # The error is the provider SDK's own unless any-llm runs with unified exceptions, so
        # predicates read status and text across the chain.
        if not (_lacks_responses_route(kwargs, exc) or _refuses_model(kwargs, exc)):
            raise
        try:
            plan = _plan_chat_completion(kwargs)
        except UnsupportedParameterError:
            raise exc from None
        logger.info(
            "%s refused /responses with %s; serving as a chat completion",
            kwargs["provider"],
            upstream_exception_shape(exc)[1],
        )
        return await _run_chat_completion(*plan, native_capture=native_capture)


def _is_otari_provider(provider: Any) -> bool:
    try:
        return LLMProvider(provider) is LLMProvider.OTARI
    except ValueError:
        return False


_STREAM_EVENT_ADAPTER: TypeAdapter[ResponseStreamEvent] = TypeAdapter(ResponseStreamEvent)


def _typed_event(event: dict[str, Any]) -> ResponseStreamEvent:
    """The openai SDK requires cache_write_tokens, and an Otari on an older SDK sends usage without
    it.
    """
    usage = (event.get("response") or {}).get("usage") or {}
    details = usage.get("input_tokens_details")
    if isinstance(details, dict):
        details.setdefault("cache_write_tokens", 0)
    return _STREAM_EVENT_ADAPTER.validate_python(event)


async def _typed_stream_events(stream: AsyncIterator[Any]) -> AsyncIterator[ResponseStreamEvent]:
    """Stopgap: any-llm's Otari provider streams plain dicts where others yield typed events; remove
    once any-llm converts them.
    """
    try:
        async for event in stream:
            yield _typed_event(event) if isinstance(event, dict) else event
    finally:
        close = getattr(stream, "aclose", None)
        if close is not None:
            await close()


def _plan_chat_completion(kwargs: dict[str, Any]) -> tuple[dict[str, Any], _ResponseEcho]:
    provider = str(LLMProvider(kwargs["provider"]).value)
    echo = _ResponseEcho.from_request(kwargs)
    return _completion_kwargs(kwargs, provider, echo), echo


async def _run_chat_completion(
    completion_kwargs: dict[str, Any], echo: _ResponseEcho, *, native_capture: NativeToolCapture | None = None
) -> Response | AsyncIterator[ResponseStreamEvent]:
    with recording_dropped_hints() as dropped:
        answer = await acompletion(**completion_kwargs)
    echo.fields.update(dict.fromkeys(dropped & {"temperature", "top_p"}))
    if completion_kwargs.get("stream"):
        assert not isinstance(answer, ChatCompletion)
        chunks = answer
        if native_capture is not None:
            chunks = native_capture.stream_original(chunks)
        return _stream_events(chunks, echo)
    assert isinstance(answer, ChatCompletion)
    completion = answer
    if native_capture is not None:
        native_capture.observe_original(completion)
    return _completion_to_response(completion, echo)


async def aresponses_via_chat_completions(
    *, native_capture: NativeToolCapture | None = None, **kwargs: Any
) -> Response | AsyncIterator[ResponseStreamEvent]:
    return await _run_chat_completion(*_plan_chat_completion(kwargs), native_capture=native_capture)


def _completion_kwargs(kwargs: dict[str, Any], provider: str, echo: _ResponseEcho) -> dict[str, Any]:
    for field in _REFUSED_FIELDS:
        if kwargs.get(field):
            raise UnsupportedParameterError(field, provider, _BRIDGE_NOTE)

    out: dict[str, Any] = {key: value for key, value in kwargs.items() if key in _SHARED_FIELDS}
    if isinstance(extra_body := out.get("extra_body"), dict):
        extra_body = {key: value for key, value in extra_body.items() if key not in _RESPONSES_ONLY_EXTRA_BODY}
        if extra_body:
            out["extra_body"] = extra_body
        else:
            del out["extra_body"]
    if isinstance(identifier := kwargs.get("safety_identifier"), str):
        out.update(
            chat_user_fields(
                kwargs["provider"],
                identifier,
                model=kwargs.get("model"),
                overrides=kwargs.get(END_USER_OVERRIDES_FIELD),
            )
        )
    out["provider"] = kwargs["provider"]
    out["model"] = kwargs["model"]
    if tools := kwargs.get("tools"):
        out["tools"] = _chat_tools(tools, provider, echo)
    out["messages"] = _messages(kwargs.get("input_data"), kwargs.get("instructions"), provider, echo.identities.copy())
    if (tool_choice := kwargs.get("tool_choice")) is not None:
        out["tool_choice"] = _chat_tool_choice(tool_choice, provider, echo)
    if (max_output_tokens := kwargs.get("max_output_tokens")) is not None:
        out["max_tokens"] = max_output_tokens
    if isinstance(reasoning := _as_dict(kwargs.get("reasoning")), dict) and reasoning.get("effort"):
        out["reasoning_effort"] = reasoning["effort"]
    if "response_format" not in out and (response_format := _chat_response_format(kwargs.get("text"))):
        out["response_format"] = response_format
    if kwargs.get("stream"):
        out["stream"] = True
        out["stream_options"] = {"include_usage": True}
    # A cache hint changes nothing about the answer, so a provider with no prompt cache key loses
    # nothing when it is left out.
    provider_class = AnyLLM.get_provider_class(LLMProvider(kwargs["provider"]))
    if getattr(provider_class, "PROMPT_CACHE_KEY_SUPPORT", None) == "unsupported":
        out.pop("prompt_cache_key", None)

    dropped = sorted(set(kwargs) - _SHARED_FIELDS - _TRANSLATED_FIELDS - set(_REFUSED_FIELDS))
    if dropped:
        logger.debug("Responses bridge to %s dropped fields with no chat equivalent: %s", provider, dropped)
    return out


def _as_dict(value: Any) -> Any:
    return value.model_dump(exclude_none=True) if isinstance(value, BaseModel) else value


def _remember_minted_items(output: list[dict[str, Any]]) -> None:
    for item in output:
        item_id = item.get("id")
        if item.get("type") in ("message", "function_call") and isinstance(item_id, str):
            _minted_items[item_id] = item
            _minted_items.move_to_end(item_id)
    while len(_minted_items) > _MINTED_ITEMS_MAX:
        _minted_items.popitem(last=False)


def _resolve_item_references(input_data: Any) -> list[Any]:
    resolved: list[Any] = []
    for raw in input_data or []:
        item = _as_dict(raw)
        if isinstance(item, dict) and item.get("type") == "item_reference":
            minted = _minted_items.get(str(item.get("id")))
            if minted is not None:
                resolved.append(minted)
            else:
                logger.debug("Dropped an item_reference the chat bridge cannot resolve")
        else:
            resolved.append(raw)
    return resolved


def _fold_orphan_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    known_calls: set[str] = set()
    folded: list[dict[str, Any]] = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            known_calls.add(str(call.get("id")))
        if message.get("role") == "tool" and str(message.get("tool_call_id")) not in known_calls:
            folded.append({"role": "user", "content": f"[tool result]\n{message.get('content') or ''}"})
        else:
            folded.append(message)
    return folded


def _messages(
    input_data: Any, instructions: Any, provider: str, identities: dict[str, tuple[str | None, str]] | None = None
) -> list[dict[str, Any]]:
    if identities is None:
        identities = {}
    messages: list[dict[str, Any]] = []
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})
    if isinstance(input_data, str):
        messages.append({"role": "user", "content": input_data})
        return messages
    # Chat tool replies are text-only and must stay together after parallel calls.
    tool_images: list[dict[str, Any]] = []
    # Later calls join this turn until every call in it has a result.
    turn: dict[str, Any] | None = None
    unanswered: set[str] = set()

    def flush_tool_images() -> None:
        if tool_images:
            parts = []
            for index, image in enumerate(tool_images, start=1):
                parts.extend([{"type": "text", "text": f"[tool image {index}]"}, image])
            messages.append({"role": "user", "content": parts})
            tool_images.clear()

    for raw in _resolve_item_references(input_data):
        item = _as_dict(raw)
        if not isinstance(item, dict):
            raise UnsupportedParameterError("input", provider, _BRIDGE_NOTE)
        item_type = item.get("type") or ("message" if "role" in item else None)
        if item_type == "message":
            flush_tool_images()
            messages.append(_chat_message(item, provider))
            turn = messages[-1] if messages[-1]["role"] == "assistant" else None
            unanswered.clear()
        elif item_type == "function_call":
            if turn is None or (messages[-1] is not turn and not unanswered):
                flush_tool_images()
                turn = {"role": "assistant", "content": None}
                messages.append(turn)
            turn.setdefault("tool_calls", []).append(_chat_tool_call(item, provider, identities))
            unanswered.add(str(item.get("call_id")))
        elif item_type == "function_call_output":
            unanswered.discard(str(item.get("call_id")))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item.get("call_id"),
                    "content": _text_of(item.get("output"), provider, tool_images=tool_images),
                }
            )
        elif item_type == "reasoning":
            continue
        else:
            raise UnsupportedParameterError(f"input item type '{item_type}'", provider, _BRIDGE_NOTE)
    flush_tool_images()
    return _fold_orphan_tool_results(messages)


def _chat_message(item: dict[str, Any], provider: str) -> dict[str, Any]:
    role = item.get("role")
    content = item.get("content")
    if role == "developer":
        role = "system"
    if role in ("assistant", "system") or isinstance(content, str):
        return {"role": role, "content": _text_of(content, provider)}
    return {"role": role, "content": [_chat_part(part, provider) for part in content or []]}


def _chat_part(raw: Any, provider: str) -> dict[str, Any]:
    part = _as_dict(raw)
    part_type = part.get("type") if isinstance(part, dict) else None
    if part_type in _TEXT_PART_TYPES:
        return {"type": "text", "text": part.get("text") or ""}
    if part_type == "input_image" and part.get("image_url"):
        image: dict[str, Any] = {"url": part["image_url"]}
        if part.get("detail"):
            image["detail"] = part["detail"]
        return {"type": "image_url", "image_url": image}
    if part_type == "input_file" and (part.get("file_data") or part.get("file_id")):
        file = {key: part[key] for key in ("file_data", "file_id", "filename") if part.get(key)}
        return {"type": "file", "file": file}
    raise UnsupportedParameterError(f"input content type '{part_type}'", provider, _BRIDGE_NOTE)


def _text_of(content: Any, provider: str, *, tool_images: list[dict[str, Any]] | None = None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    texts: list[str] = []
    for raw in content:
        part = _as_dict(raw)
        part_type = part.get("type") if isinstance(part, dict) else None
        if part_type in _TEXT_PART_TYPES:
            texts.append(str(part.get("text") or ""))
        elif part_type == "input_image" and tool_images is not None:
            tool_images.append(_chat_part(part, provider))
            texts.append(f"[tool image {len(tool_images)}]")
        elif part_type == "refusal":
            texts.append(str(part.get("refusal") or ""))
        else:
            raise UnsupportedParameterError(f"input content type '{part_type}'", provider, _BRIDGE_NOTE)
    return "".join(texts)


def _qualified_name(namespace: str, name: str) -> str:
    qualified = f"{namespace}__{name}"
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", qualified):
        return qualified
    digest = hashlib.sha256(qualified.encode()).hexdigest()[:16]
    return re.sub(r"[^a-zA-Z0-9_-]", "_", qualified[:47]) + "_" + digest


def _chat_tool_call(
    item: dict[str, Any], provider: str, identities: dict[str, tuple[str | None, str]]
) -> dict[str, Any]:
    name, namespace = item.get("name"), item.get("namespace")
    if isinstance(name, str):
        identity = (namespace, name)
        if namespace:
            name = _qualified_name(namespace, name)
        if identities.setdefault(name, identity) != identity:
            raise UnsupportedParameterError("ambiguous namespace tool", provider, _BRIDGE_NOTE)
    return {
        "id": item.get("call_id"),
        "type": "function",
        "function": {"name": name, "arguments": item.get("arguments") or "{}"},
    }


def _chat_tools(tools: list[Any], provider: str, echo: _ResponseEcho) -> list[dict[str, Any]]:
    result = []
    for raw in tools:
        tool = _as_dict(raw)
        if not isinstance(tool, dict) or tool.get("type") != "namespace":
            chat = _chat_tool(tool, provider)
            name = (chat.get("function") or {}).get("name") or chat.get("name")
            if isinstance(name, str):
                if name in echo.identities and echo.identities[name][0] is not None:
                    raise UnsupportedParameterError("ambiguous namespace tool", provider, _BRIDGE_NOTE)
                echo.identities[name] = (None, name)
            result.append(chat)
            continue
        namespace, children = tool.get("name"), tool.get("tools")
        if not isinstance(namespace, str) or not namespace or not isinstance(children, list) or not children:
            raise UnsupportedParameterError("namespace tool", provider, _BRIDGE_NOTE)
        for child in children:
            child = _as_dict(child)
            if (
                not isinstance(child, dict)
                or child.get("type") != "function"
                or not isinstance(child.get("name"), str)
                or not child["name"]
                or "function" in child
            ):
                raise UnsupportedParameterError("namespace member", provider, _BRIDGE_NOTE)
            qualified = _qualified_name(namespace, child["name"])
            if qualified in echo.identities:
                raise UnsupportedParameterError("ambiguous namespace tool", provider, _BRIDGE_NOTE)
            echo.identities[qualified] = (namespace, child["name"])
            member = {**child, "name": qualified}
            if isinstance(description := tool.get("description"), str) and description:
                member["description"] = f"{description}\n\n{child.get('description') or ''}".rstrip()
            result.append(_chat_tool(member, provider))
    return result


def _chat_tool(raw: Any, provider: str) -> dict[str, Any]:
    tool = _as_dict(raw)
    tool_type = tool.get("type") if isinstance(tool, dict) else None
    if isinstance(tool, dict) and provider == "anthropic":
        # any-llm preserves Anthropic's server-tool options through Chat conversion.
        if is_anthropic_web_search_tool(tool) or (
            tool.get("name") == "code_execution"
            and isinstance(tool_type, str)
            and re.fullmatch(r"code_execution_[0-9]{8}", tool_type)
        ):
            return tool
    if not isinstance(tool, dict) or tool_type != "function":
        raise UnsupportedParameterError(f"tool type '{tool_type}'", provider, _BRIDGE_NOTE)
    if "function" in tool:
        return tool
    function = {key: tool[key] for key in ("name", "description", "parameters", "strict") if tool.get(key) is not None}
    return {"type": "function", "function": function}


def _chat_tool_choice(raw: Any, provider: str, echo: _ResponseEcho) -> Any:
    choice = _as_dict(raw)
    if isinstance(choice, str):
        return choice
    if isinstance(choice, dict) and choice.get("type") == "allowed_tools":
        mode, tools = choice.get("mode"), choice.get("tools")
        if (
            provider == "anthropic"
            or mode not in ("auto", "required")
            or not isinstance(tools, list)
            or not tools
            or not all(isinstance(tool, dict) and tool.get("type") == "function" for tool in tools)
        ):
            raise UnsupportedParameterError("tool_choice", provider, _BRIDGE_NOTE)
        allowed = [_chat_tool_choice(tool, provider, echo) for tool in tools]
        return {"type": "allowed_tools", "allowed_tools": {"mode": mode, "tools": allowed}}
    if isinstance(choice, dict) and choice.get("type") == "function":
        function = choice.get("function") or choice
        if not isinstance(function, dict) or not isinstance(name := function.get("name"), str):
            raise UnsupportedParameterError("tool_choice", provider, _BRIDGE_NOTE)
        namespace = choice.get("namespace", function.get("namespace"))
        if namespace is not None:
            if not isinstance(namespace, str) or not namespace:
                raise UnsupportedParameterError("tool_choice", provider, _BRIDGE_NOTE)
            qualified = _qualified_name(namespace, name)
            if echo.identities.get(qualified) != (namespace, name):
                raise UnsupportedParameterError("tool_choice", provider, _BRIDGE_NOTE)
            name = qualified
        elif echo.identities.get(name) != (None, name):
            matches = [alias for alias, (_, original) in echo.identities.items() if original == name]
            if len(matches) > 1:
                raise UnsupportedParameterError("ambiguous namespace tool_choice", provider, _BRIDGE_NOTE)
            if not matches:
                raise UnsupportedParameterError("tool_choice", provider, _BRIDGE_NOTE)
            name = matches[0]
        return {"type": "function", "function": {"name": name}}
    raise UnsupportedParameterError("tool_choice", provider, _BRIDGE_NOTE)


def _chat_response_format(raw: Any) -> dict[str, Any] | None:
    text = _as_dict(raw)
    fmt = _as_dict(text.get("format")) if isinstance(text, dict) else None
    if not isinstance(fmt, dict):
        return None
    if fmt.get("type") == "json_schema":
        schema = {key: fmt[key] for key in ("name", "description", "schema", "strict") if fmt.get(key) is not None}
        return {"type": "json_schema", "json_schema": schema}
    if fmt.get("type") == "json_object":
        return {"type": "json_object"}
    return None


class _ResponseEcho:
    def __init__(self, fields: dict[str, Any]) -> None:
        self.fields = fields
        self.identities: dict[str, tuple[str | None, str]] = {}

    def function_call(self, item_id: str, call_id: str, name: str, arguments: str, status: str) -> dict[str, Any]:
        item = _function_call_item(item_id, call_id, name, arguments, status)
        namespace, original = self.identities.get(name, (None, name))
        if namespace is not None:
            item["namespace"], item["name"] = namespace, original
        return item

    @classmethod
    def from_request(cls, kwargs: dict[str, Any]) -> _ResponseEcho:
        tool_choice = _as_dict(kwargs.get("tool_choice"))
        tools = [
            tool
            for tool in (_as_dict(raw) for raw in kwargs.get("tools") or [])
            if isinstance(tool, dict) and tool.get("type") in ("function", "namespace") and "function" not in tool
        ]
        return cls(
            {
                "model": kwargs["model"],
                "instructions": kwargs.get("instructions") if isinstance(kwargs.get("instructions"), str) else None,
                "tools": tools,
                "tool_choice": tool_choice if tool_choice is not None else "auto",
                "parallel_tool_calls": kwargs.get("parallel_tool_calls", True),
                "temperature": kwargs.get("temperature"),
                "top_p": kwargs.get("top_p"),
                "max_output_tokens": kwargs.get("max_output_tokens"),
            }
        )

    def response(
        self,
        *,
        response_id: str,
        created_at: float,
        model: str | None,
        status: str,
        output: list[dict[str, Any]],
        finish_reason: str | None = None,
        usage: Any = None,
    ) -> Response:
        incomplete = _INCOMPLETE_REASONS.get(finish_reason or "") if status != "in_progress" else None
        if status != "in_progress":
            _remember_minted_items(output)
        body: dict[str, Any] = {
            **self.fields,
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "model": model or self.fields["model"],
            "status": "incomplete" if incomplete else status,
            "incomplete_details": {"reason": incomplete} if incomplete else None,
            "output": output,
            "usage": _responses_usage(usage),
        }
        response = Response.model_validate(body)
        if response.usage is not None and reported_cache_read_tokens_of(usage) is None:
            response.usage.input_tokens_details.model_fields_set.discard("cached_tokens")
        return response


_INCOMPLETE_REASONS = {"length": "max_output_tokens", "content_filter": "content_filter"}


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _responses_usage(usage: Any) -> dict[str, Any] | None:
    if usage is None:
        return None
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    return {
        "input_tokens": usage.prompt_tokens or 0,
        "input_tokens_details": {
            "cached_tokens": getattr(prompt_details, "cached_tokens", None) or 0,
            "cache_write_tokens": getattr(prompt_details, "cache_write_tokens", None) or 0,
        },
        "output_tokens": usage.completion_tokens or 0,
        "output_tokens_details": {
            "reasoning_tokens": getattr(completion_details, "reasoning_tokens", None) or 0,
            **({"image_tokens": image} if (image := getattr(completion_details, "image_tokens", None)) else {}),
        },
        "total_tokens": usage.total_tokens or 0,
        # Chat reports provider-run searches as server_tool_use; Responses billing reads them where
        # OpenAI puts its own.
        **(
            {"tool_usage": {"web_search": {"num_requests": searches}}}
            if (searches := provider_web_searches_of(usage))
            else {}
        ),
    }


def _reasoning_item(item_id: str, text: str, status: str) -> dict[str, Any]:
    content = [{"type": "reasoning_text", "text": text}] if text or status == "completed" else []
    return {"type": "reasoning", "id": item_id, "summary": [], "content": content, "status": status}


def _message_item(item_id: str, text: str | None, status: str, refusal: str | None = None) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if text is not None:
        content.append({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
    if refusal:
        content.append({"type": "refusal", "refusal": refusal})
    return {"type": "message", "id": item_id, "role": "assistant", "status": status, "content": content}


def _function_call_item(item_id: str, call_id: str, name: str, arguments: str, status: str) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": item_id,
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status,
    }


def _completion_to_response(completion: ChatCompletion, echo: _ResponseEcho) -> Response:
    output: list[dict[str, Any]] = []
    finish_reason: str | None = None
    if completion.choices:
        choice = completion.choices[0]
        finish_reason = choice.finish_reason
        message = choice.message
        reasoning = getattr(message, "reasoning", None)
        if reasoning is not None and reasoning.content:
            output.append(_reasoning_item(_new_id(_REASONING_ID_STEM), reasoning.content, "completed"))
        if message.content or message.refusal:
            output.append(_message_item(_new_id("msg"), message.content or None, "completed", message.refusal))
        for call in message.tool_calls or []:
            function = getattr(call, "function", None)
            if function is None:
                continue
            output.append(
                echo.function_call(_new_id("fc"), call.id, function.name, function.arguments or "{}", "completed")
            )
    return echo.response(
        response_id=_new_id("resp"),
        created_at=float(completion.created or time.time()),
        model=completion.model,
        status="completed",
        output=output,
        finish_reason=finish_reason,
        usage=completion.usage,
    )


class _ToolCallState:
    def __init__(self) -> None:
        self.item_id = _new_id("fc")
        self.call_id = ""
        self.name = ""
        self.arguments = ""
        self.output_index: int | None = None


class _StreamTranslator:
    """Every tool call closes when the stream ends, since chunks may interleave their argument
    fragments.
    """

    def __init__(self, echo: _ResponseEcho) -> None:
        self.echo = echo
        self.response_id = _new_id("resp")
        self.created_at = time.time()
        self.model: str | None = None
        self.sequence = 0
        self.output: list[dict[str, Any]] = []
        self.reasoning: tuple[int, str] | None = None
        self.reasoning_text = ""
        self.text: tuple[int, str] | None = None
        self.text_parts: list[dict[str, Any]] = []
        self.tool_calls: dict[int, _ToolCallState] = {}
        self.finish_reason: str | None = None
        self.usage: Any = None

    def _event(self, event_type: str, **fields: Any) -> ResponseStreamEvent:
        payload = {"type": event_type, "sequence_number": self.sequence, **fields}
        self.sequence += 1
        return _STREAM_EVENTS[event_type].model_validate(payload)  # type: ignore[return-value]

    def _snapshot(self, status: str) -> Response:
        return self.echo.response(
            response_id=self.response_id,
            created_at=self.created_at,
            model=self.model,
            status=status,
            output=list(self.output),
            finish_reason=self.finish_reason,
            usage=self.usage if status != "in_progress" else None,
        )

    def reported(self) -> Response:
        return self.echo.response(
            response_id=self.response_id,
            created_at=self.created_at,
            model=self.model,
            status="failed",
            output=[],
            usage=self.usage,
        )

    def start(self) -> list[ResponseStreamEvent]:
        snapshot = self._snapshot("in_progress")
        return [
            self._event("response.created", response=snapshot),
            self._event("response.in_progress", response=snapshot),
        ]

    def feed(self, chunk: ChatCompletionChunk) -> list[ResponseStreamEvent]:
        events: list[ResponseStreamEvent] = []
        self.model = self.model or chunk.model
        if chunk.usage is not None:
            self.usage = chunk.usage
        for choice in chunk.choices[:1]:
            delta = choice.delta
            reasoning = getattr(delta, "reasoning", None)
            if reasoning is not None and reasoning.content:
                events.extend(self._reasoning_delta(reasoning.content))
            if delta.content:
                events.extend(self._text_delta("output_text", delta.content))
            if delta.refusal:
                events.extend(self._text_delta("refusal", delta.refusal))
            for call in delta.tool_calls or []:
                events.extend(self._tool_call_delta(call))
            if choice.finish_reason:
                self.finish_reason = choice.finish_reason
        return events

    def finish(self) -> list[ResponseStreamEvent]:
        events = self._close_reasoning() + self._close_text()
        for state in self.tool_calls.values():
            if state.output_index is None:
                events.extend(self._open_tool_call(state))
            item = self.echo.function_call(
                state.item_id, state.call_id, state.name, state.arguments or "{}", "completed"
            )
            self.output[state.output_index] = item  # type: ignore[index]
            events.append(
                self._event(
                    "response.function_call_arguments.done",
                    item_id=state.item_id,
                    output_index=state.output_index,
                    name=item["name"],
                    arguments=item["arguments"],
                )
            )
            events.append(self._event("response.output_item.done", output_index=state.output_index, item=item))
        snapshot = self._snapshot("completed")
        terminal = "response.incomplete" if snapshot.status == "incomplete" else "response.completed"
        events.append(self._event(terminal, response=snapshot))
        return events

    def _open_item(self, item: dict[str, Any]) -> tuple[int, ResponseStreamEvent]:
        index = len(self.output)
        self.output.append(item)
        return index, self._event("response.output_item.added", output_index=index, item=item)

    def _reasoning_delta(self, delta: str) -> list[ResponseStreamEvent]:
        events: list[ResponseStreamEvent] = []
        if self.reasoning is None:
            item_id = _new_id(_REASONING_ID_STEM)
            index, added = self._open_item(_reasoning_item(item_id, "", "in_progress"))
            self.reasoning = (index, item_id)
            events += [
                added,
                self._event(
                    "response.content_part.added",
                    item_id=item_id,
                    output_index=index,
                    content_index=0,
                    part={"type": "reasoning_text", "text": ""},
                ),
            ]
        index, item_id = self.reasoning
        self.reasoning_text += delta
        events.append(
            self._event(
                "response.reasoning_text.delta", item_id=item_id, output_index=index, content_index=0, delta=delta
            )
        )
        return events

    def _close_reasoning(self) -> list[ResponseStreamEvent]:
        if self.reasoning is None:
            return []
        index, item_id = self.reasoning
        self.reasoning = None
        text, self.reasoning_text = self.reasoning_text, ""
        item = _reasoning_item(item_id, text, "completed")
        self.output[index] = item
        part = {"type": "reasoning_text", "text": text}
        return [
            self._event(
                "response.reasoning_text.done",
                item_id=item_id,
                output_index=index,
                content_index=0,
                text=text,
            ),
            self._event("response.content_part.done", item_id=item_id, output_index=index, content_index=0, part=part),
            self._event("response.output_item.done", output_index=index, item=item),
        ]

    def _text_delta(self, kind: str, delta: str) -> list[ResponseStreamEvent]:
        """``kind`` is the content part's type, ``output_text`` or ``refusal``."""
        events = self._close_reasoning()
        if self.text is None:
            item_id = _new_id("msg")
            index, added = self._open_item(_message_item(item_id, None, "in_progress"))
            self.text = (index, item_id)
            self.text_parts = []
            events.append(added)
        index, item_id = self.text
        field = "refusal" if kind == "refusal" else "text"
        extras: dict[str, Any] = {} if kind == "refusal" else {"logprobs": []}
        content_index = next((i for i, part in enumerate(self.text_parts) if part["type"] == kind), None)
        if content_index is None:
            content_index = len(self.text_parts)
            part = {"type": kind, field: "", **extras}
            if kind == "output_text":
                part["annotations"] = []
            self.text_parts.append(part)
            events.append(
                self._event(
                    "response.content_part.added",
                    item_id=item_id,
                    output_index=index,
                    content_index=content_index,
                    part=dict(part),
                )
            )
        self.text_parts[content_index][field] += delta
        events.append(
            self._event(
                f"response.{kind}.delta",
                item_id=item_id,
                output_index=index,
                content_index=content_index,
                delta=delta,
                **extras,
            )
        )
        return events

    def _close_text(self) -> list[ResponseStreamEvent]:
        if self.text is None:
            return []
        index, item_id = self.text
        self.text = None
        item = {**_message_item(item_id, None, "completed"), "content": self.text_parts}
        self.output[index] = item
        events: list[ResponseStreamEvent] = []
        for content_index, part in enumerate(self.text_parts):
            kind = part["type"]
            done: dict[str, Any] = (
                {"refusal": part["refusal"]} if kind == "refusal" else {"text": part["text"], "logprobs": []}
            )
            events.append(
                self._event(
                    f"response.{kind}.done",
                    item_id=item_id,
                    output_index=index,
                    content_index=content_index,
                    **done,
                )
            )
            events.append(
                self._event(
                    "response.content_part.done",
                    item_id=item_id,
                    output_index=index,
                    content_index=content_index,
                    part=part,
                )
            )
        events.append(self._event("response.output_item.done", output_index=index, item=item))
        return events

    def _tool_call_delta(self, call: Any) -> list[ResponseStreamEvent]:
        state = self.tool_calls.setdefault(call.index, _ToolCallState())
        function = call.function
        state.call_id = state.call_id or call.id or ""
        if function is not None and function.name:
            state.name = state.name or function.name
        fragment = (function.arguments if function is not None else None) or ""
        state.arguments += fragment
        if state.output_index is None:
            return self._open_tool_call(state) if state.name else []
        if not fragment:
            return []
        return [
            self._event(
                "response.function_call_arguments.delta",
                item_id=state.item_id,
                output_index=state.output_index,
                delta=fragment,
            )
        ]

    def _open_tool_call(self, state: _ToolCallState) -> list[ResponseStreamEvent]:
        events = self._close_reasoning() + self._close_text()
        state.call_id = state.call_id or _new_id("call")
        index, added = self._open_item(
            self.echo.function_call(state.item_id, state.call_id, state.name, "", "in_progress")
        )
        state.output_index = index
        events.append(added)
        if state.arguments:
            events.append(
                self._event(
                    "response.function_call_arguments.delta",
                    item_id=state.item_id,
                    output_index=index,
                    delta=state.arguments,
                )
            )
        return events


async def _stream_events(
    chunks: AsyncIterator[ChatCompletionChunk], echo: _ResponseEcho
) -> AsyncIterator[ResponseStreamEvent]:
    translator = _StreamTranslator(echo)
    try:
        # Waiting for the first chunk lets a provider that fails on its first read fail the attempt
        # before anything reached the client.
        first = await anext(chunks, None)
        if first is None:
            return
        for event in translator.start():
            yield event
        received = 1
        for event in translator.feed(first):
            yield event
        async for chunk in chunks:
            received += 1
            for event in translator.feed(chunk):
                yield event
        # The chunk ending a chat completion carries finish_reason; chunks that stop short of it are
        # a cut stream.
        if translator.finish_reason is None:
            raise IncompleteStreamError(received)
        for event in translator.finish():
            yield event
    except Exception as exc:
        if translator.usage is not None:
            leave_cut_round(exc, translator.reported())
        raise
    finally:
        close = getattr(chunks, "aclose", None)
        if close is not None:
            await close()
