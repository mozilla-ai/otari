"""any-llm's module-level calls build a new SDK and HTTP client per call; these keep one provider
per credential and options so its pool is reused.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Hashable
from typing import Any
from weakref import WeakKeyDictionary

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import AnyLLMError, UnsupportedParameterError
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk
from any_llm.types.messages import MessageResponse, MessageStreamEvent, ParsedBetaMessage, ParsedMessage
from any_llm.types.responses import ParsedResponse, Response, ResponseStreamEvent
from openai import BadRequestError
from openresponses_types import ResponseResource

from gateway.log_config import logger
from gateway.services.providers import _openai_request_transform

_openai_request_transform.install()

# Bounded per event loop so rotating credentials cannot grow it without limit; SDK client
# connections belong to the loop that opened them.
_MAX_PROVIDERS = 256
_providers: WeakKeyDictionary[asyncio.AbstractEventLoop, OrderedDict[Hashable, AnyLLM]] = WeakKeyDictionary()


class _Uncacheable(Exception): ...


def _freeze(value: Any) -> Hashable:
    """An object raises instead: one keyed by identity could match a later object given the same id,
    handing a request another's client.
    """
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise _Uncacheable


def provider_for(
    provider: str | LLMProvider,
    api_key: str | None,
    api_base: str | None,
    client_args: dict[str, Any] | None,
) -> AnyLLM:
    try:
        key = (str(provider), api_key, api_base, _freeze(client_args or {}))
    except _Uncacheable:
        return AnyLLM.create(provider, api_key=api_key, api_base=api_base, **client_args or {})
    cache = _providers.setdefault(asyncio.get_running_loop(), OrderedDict())
    llm = cache.get(key)
    if llm is not None:
        cache.move_to_end(key)
        return llm
    llm = AnyLLM.create(provider, api_key=api_key, api_base=api_base, **client_args or {})
    cache[key] = llm
    if len(cache) > _MAX_PROVIDERS:
        cache.popitem(last=False)
    return llm


def _without_unsupported_cache_key(llm: AnyLLM, kwargs: dict[str, Any]) -> dict[str, Any]:
    """``prompt_cache_key`` is a hint that changes nothing about the answer, so a candidate without
    the parameter is served without it.
    """
    if llm.PROMPT_CACHE_KEY_SUPPORT == "unsupported" and "prompt_cache_key" in kwargs:
        return {name: value for name, value in kwargs.items() if name != "prompt_cache_key"}
    return kwargs


def _split(model: str, provider: str | LLMProvider | None) -> tuple[str | LLMProvider, str]:
    if provider is None:
        return AnyLLM.split_model_provider(model)
    return AnyLLM.resolve_provider_key(provider), model


def _together_rejected_effort(exc: BadRequestError | AnyLLMError) -> bool:
    error = exc.original_exception if isinstance(exc, AnyLLMError) else exc
    if not isinstance(error, BadRequestError) or not isinstance(error.body, dict):
        return False
    message = error.body.get("message")
    return isinstance(message, str) and message.startswith(
        "litellm.UnsupportedParamsError: together_ai does not support parameters: ['reasoning_effort'],"
    )


# These raise a bare `reasoning_effort` only for a model that takes no level at all. Gemini raises it
# for one level a reasoning model lacks, an explicit "none" included, so dropping it would change the answer.
_PROVIDERS_REFUSING_ONLY_MODELS_WITHOUT_REASONING = frozenset({"bedrock", "cohere"})


def _refused_reasoning(error: BadRequestError | AnyLLMError) -> bool:
    if isinstance(error, UnsupportedParameterError):
        return (
            error.parameter_name == "reasoning_effort"
            and error.provider_name in _PROVIDERS_REFUSING_ONLY_MODELS_WITHOUT_REASONING
        )
    return _together_rejected_effort(error)


def _without_reasoning_effort(kwargs: dict[str, Any]) -> dict[str, Any] | None:
    if kwargs.get("reasoning_effort") is None:
        return None
    return {name: value for name, value in kwargs.items() if name != "reasoning_effort"}


def _without_thinking(kwargs: dict[str, Any]) -> dict[str, Any] | None:
    """any-llm turns `thinking` and `output_config.effort` (carried in `output_format`) into the
    `reasoning_effort` of a bridged model.
    """
    output_format = kwargs.get("output_format")
    effort = isinstance(output_format, dict) and "effort" in output_format
    if kwargs.get("thinking") is None and not effort:
        return None
    lighter = {name: value for name, value in kwargs.items() if name != "thinking"}
    if isinstance(output_format, dict) and effort:
        rest = {name: value for name, value in output_format.items() if name != "effort"}
        if rest:
            lighter["output_format"] = rest
        else:
            del lighter["output_format"]
    return lighter


async def _unless_reasoning_refused[T](
    model: str,
    call: Callable[[dict[str, Any]], Awaitable[T]],
    kwargs: dict[str, Any],
    without: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> T:
    """A reasoning level is a hint, so a model that takes none is served without it. Each refusal
    comes before the provider serves anything, so nothing is billed twice.
    """
    try:
        return await call(kwargs)
    except (BadRequestError, AnyLLMError) as error:
        if not _refused_reasoning(error) or (lighter := without(kwargs)) is None:
            raise
    logger.debug("%s takes no reasoning level; serving the request without one", model)
    return await call(lighter)


async def acompletion(
    model: str,
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
    provider_key, model_id = _split(model, provider)
    llm = provider_for(provider_key, api_key, api_base, client_args)
    result: ChatCompletion | AsyncIterator[ChatCompletionChunk] = await _unless_reasoning_refused(
        model,
        lambda sent: llm.acompletion(model=model_id, **sent),
        _without_unsupported_cache_key(llm, kwargs),
        _without_reasoning_effort,
    )
    return result


async def aresponses(
    model: str,
    *args: Any,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]:
    if args:
        kwargs["input_data"] = args[0]
    provider_key, model_id = _split(model, provider)
    llm = provider_for(provider_key, api_key, api_base, client_args)
    result: ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]
    result = await llm.aresponses(model=model_id, **kwargs)
    return result


async def amessages(
    model: str,
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
    provider_key, model_id = _split(model, provider)
    llm = provider_for(provider_key, api_key, api_base, client_args)
    return await _unless_reasoning_refused(
        model,
        lambda sent: llm.amessages(model=model_id, **sent),
        _without_unsupported_cache_key(llm, kwargs),
        _without_thinking,
    )
