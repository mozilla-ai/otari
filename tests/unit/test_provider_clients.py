import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from any_llm import AnyLLM
from any_llm.exceptions import RateLimitError, UnsupportedParameterError
from botocore.exceptions import ClientError
from openai import BadRequestError

from gateway.services.inference._responses_bridge import aresponses_via_chat_completions
from gateway.services.providers import acompletion, amessages, aresponses, provider_for


@pytest.fixture
def created() -> Any:
    with patch.object(AnyLLM, "create", side_effect=lambda *a, **k: MagicMock()) as create:
        yield create


@pytest.mark.asyncio
async def test_the_same_credentials_reuse_one_provider(created: Any) -> None:
    first = provider_for("openai", "sk-a", "https://api.example/v1", {"timeout": 30})
    second = provider_for("openai", "sk-a", "https://api.example/v1", {"timeout": 30})

    assert first is second
    assert created.call_count == 1


@pytest.mark.asyncio
async def test_a_different_key_base_or_option_builds_its_own(created: Any) -> None:
    base = provider_for("openai", "sk-a", "https://api.example/v1", None)

    assert provider_for("openai", "sk-b", "https://api.example/v1", None) is not base
    assert provider_for("openai", "sk-a", "https://other.example/v1", None) is not base
    assert provider_for("openai", "sk-a", "https://api.example/v1", {"max_retries": 0}) is not base
    assert provider_for("anthropic", "sk-a", "https://api.example/v1", None) is not base
    assert created.call_count == 5


@pytest.mark.asyncio
async def test_nested_plain_options_key_the_cache_by_value(created: Any) -> None:
    first = provider_for("openai", None, None, {"default_headers": {"a": "1"}, "scopes": ["x"]})
    second = provider_for("openai", None, None, {"scopes": ["x"], "default_headers": {"a": "1"}})

    assert first is second
    assert created.call_count == 1


@pytest.mark.asyncio
async def test_an_object_option_builds_a_provider_every_call(created: Any) -> None:
    http_client = object()

    first = provider_for("openai", None, None, {"http_client": http_client})
    second = provider_for("openai", None, None, {"http_client": http_client})

    assert first is not second
    assert created.call_count == 2


@pytest.mark.asyncio
async def test_the_cache_is_bounded(created: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gateway.services.providers._provider_clients._MAX_PROVIDERS", 2)
    oldest = provider_for("openai", "sk-1", None, None)
    provider_for("openai", "sk-2", None, None)
    provider_for("openai", "sk-3", None, None)

    assert provider_for("openai", "sk-1", None, None) is not oldest


@pytest.mark.asyncio
async def test_a_failed_build_is_not_cached() -> None:
    with patch.object(AnyLLM, "create", side_effect=[ValueError("no key"), MagicMock()]):
        with pytest.raises(ValueError, match="no key"):
            provider_for("openai", None, None, None)
        assert provider_for("openai", None, None, None) is not None


@pytest.mark.asyncio
async def test_the_calls_forward_like_any_llms_own(created: Any) -> None:
    done: Any = object()
    resp: Any = object()
    llm = MagicMock(acompletion=AsyncMock(return_value=done), aresponses=AsyncMock(return_value=resp))
    created.side_effect = lambda *a, **k: llm

    assert await acompletion(model="openai:gpt-5", api_key="sk", messages=[], stream=False) is done
    llm.acompletion.assert_awaited_once_with(model="gpt-5", messages=[], stream=False)
    created.assert_called_once_with("openai", api_key="sk", api_base=None)

    assert await aresponses("gpt-5", [], provider="openai", api_key="sk") is resp
    llm.aresponses.assert_awaited_once_with(model="gpt-5", input_data=[])


@pytest.mark.asyncio
@pytest.mark.parametrize(("support", "forwarded"), [("unsupported", False), ("supported", True), ("passthrough", True)])
async def test_a_prompt_cache_key_reaches_only_a_provider_that_takes_it(
    created: Any, support: str, forwarded: bool
) -> None:
    llm = MagicMock(PROMPT_CACHE_KEY_SUPPORT=support, acompletion=AsyncMock(), amessages=AsyncMock())
    created.side_effect = lambda *a, **k: llm

    await acompletion(model="deepseek:deepseek-v4", messages=[], prompt_cache_key="k")
    await amessages(model="deepseek:deepseek-v4", messages=[], max_tokens=1, prompt_cache_key="k")

    cache_key = {"prompt_cache_key": "k"} if forwarded else {}
    llm.acompletion.assert_awaited_once_with(model="deepseek-v4", messages=[], **cache_key)
    llm.amessages.assert_awaited_once_with(model="deepseek-v4", messages=[], max_tokens=1, **cache_key)


_TOGETHER_REJECTION = (
    "litellm.UnsupportedParamsError: together_ai does not support parameters: ['reasoning_effort'], "
    "for model=deepseek-ai/DeepSeek-V4.1-Flash-1017. No fallback model group found."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("unified", [False, True])
async def test_together_proxy_retries_once_without_rejected_effort(stream: bool, unified: bool) -> None:
    bodies: list[dict[str, Any]] = []

    def proxy(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx2.Response(400, json={"error": {"message": _TOGETHER_REJECTION}})
        if stream:
            return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text="data: [DONE]\n\n")
        return httpx2.Response(
            200, json={"id": "ok", "object": "chat.completion", "created": 1, "model": "alias", "choices": []}
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(proxy)) as client:
        await acompletion(
            model="openai:alias",
            api_base="https://proxy.example/v1",
            api_key="test",
            client_args={"http_client": client, "unified_exceptions": unified},
            messages=[{"role": "user", "content": "hello"}],
            stream=stream,
            reasoning_effort="low",
            max_tokens=100,
        )

    first, second = bodies
    assert first.pop("reasoning_effort") == "low"
    assert second == first


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "kwargs"),
    [
        (_TOGETHER_REJECTION, {}),
        (_TOGETHER_REJECTION.replace("'reasoning_effort'", "'reasoning_effort', 'tools'"), {"reasoning_effort": "low"}),
        ("Invalid reasoning_effort", {"reasoning_effort": "low"}),
    ],
)
async def test_other_bad_requests_are_not_retried(created: Any, message: str, kwargs: dict[str, Any]) -> None:
    response = httpx2.Response(400, request=httpx2.Request("POST", "https://proxy.example"))
    error = BadRequestError(message, response=response, body={"message": message})
    llm = MagicMock(acompletion=AsyncMock(side_effect=error))
    created.side_effect = lambda *a, **k: llm
    with pytest.raises(BadRequestError):
        await acompletion(model="openai:alias", messages=[], **kwargs)
    llm.acompletion.assert_awaited_once()


class _BedrockStream(list[dict[str, Any]]):
    def close(self) -> None: ...


class _FakeBedrock:
    """Stands in for boto3's bedrock-runtime client, so any-llm's own request building runs."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def converse(self, **request: Any) -> dict[str, Any]:
        self.sent.append(request)
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
            "metrics": {"latencyMs": 1},
        }

    def converse_stream(self, **request: Any) -> dict[str, Any]:
        self.sent.append(request)
        return {
            "stream": _BedrockStream(
                [
                    {"messageStart": {"role": "assistant"}},
                    {"contentBlockDelta": {"delta": {"text": "hi"}, "contentBlockIndex": 0}},
                    {"contentBlockStop": {"contentBlockIndex": 0}},
                    {"messageStop": {"stopReason": "end_turn"}},
                    {"metadata": {"usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6}}},
                ]
            )
        }


_QWEN_ON_BEDROCK = "qwen.qwen3-coder-30b-a3b-v1:0"
_CLAUDE_ON_BEDROCK = "anthropic.claude-sonnet-4-5-20250929-v1:0"
_TOOL = {"name": "Read", "description": "Read a file", "input_schema": {"type": "object", "properties": {}}}
# What Claude Code sends on every turn of its main loop.
_CLAUDE_CODE_TURN: dict[str, Any] = {
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 32000,
    "tools": [_TOOL],
    "thinking": {"type": "adaptive"},
    "output_format": {"effort": "high"},
}
_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}},
    "required": ["title"],
    "additionalProperties": False,
}


def _bedrock(fake: _FakeBedrock) -> dict[str, Any]:
    return {"provider": "bedrock", "client_args": {"client": fake, "region_name": "us-east-1"}}


async def _drained(result: Any, stream: bool) -> Any:
    return [event async for event in result] if stream else result


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_bedrock_model_without_reasoning_answers_a_claude_code_turn(stream: bool) -> None:
    fake = _FakeBedrock()

    result = await amessages(model=_QWEN_ON_BEDROCK, stream=stream, **_CLAUDE_CODE_TURN, **_bedrock(fake))

    assert await _drained(result, stream)
    (sent,) = fake.sent
    assert "reasoning_config" not in sent.get("additionalModelRequestFields", {})
    assert sent["toolConfig"]["tools"][0]["toolSpec"]["name"] == "Read"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_chat_completion_on_such_a_model_loses_only_its_reasoning_effort(stream: bool) -> None:
    fake = _FakeBedrock()

    result = await acompletion(
        model=_QWEN_ON_BEDROCK,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.2,
        reasoning_effort="low",
        stream=stream,
        **_bedrock(fake),
    )

    assert await _drained(result, stream)
    (sent,) = fake.sent
    assert sent["inferenceConfig"] == {"maxTokens": 64, "temperature": 0.2}
    assert "reasoning_config" not in sent.get("additionalModelRequestFields", {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_format",
    [
        {"format": {"type": "json_schema", "schema": _SCHEMA}},
        {"format": {"type": "json_schema", "schema": _SCHEMA}, "effort": "high"},
    ],
)
async def test_a_requested_format_is_still_refused(output_format: dict[str, Any]) -> None:
    fake = _FakeBedrock()

    with pytest.raises(UnsupportedParameterError) as refused:
        await amessages(
            model=_QWEN_ON_BEDROCK,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=64,
            thinking={"type": "adaptive"},
            output_format=output_format,
            **_bedrock(fake),
        )

    assert refused.value.parameter_name == "response_format"
    assert fake.sent == []


@pytest.mark.asyncio
async def test_a_reasoning_level_the_model_does_not_offer_is_still_refused() -> None:
    fake = _FakeBedrock()

    with pytest.raises(UnsupportedParameterError) as refused:
        await acompletion(
            model="openai.gpt-oss-120b-1:0",
            messages=[{"role": "user", "content": "hi"}],
            reasoning_effort="max",
            **_bedrock(fake),
        )

    assert refused.value.parameter_name == "reasoning_effort 'max'"
    assert fake.sent == []


@pytest.mark.asyncio
async def test_claude_on_bedrock_keeps_its_reasoning() -> None:
    fake = _FakeBedrock()

    await acompletion(
        model=_CLAUDE_ON_BEDROCK,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=4000,
        reasoning_effort="low",
        **_bedrock(fake),
    )

    (sent,) = fake.sent
    assert sent["additionalModelRequestFields"]["reasoning_config"]["type"] == "enabled"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_responses_request_bridged_to_such_a_model_loses_only_its_reasoning(stream: bool) -> None:
    fake = _FakeBedrock()

    result = await aresponses_via_chat_completions(
        model=_QWEN_ON_BEDROCK,
        input_data="hi",
        max_output_tokens=64,
        reasoning={"effort": "high"},
        stream=stream,
        **_bedrock(fake),
    )

    assert await _drained(result, stream)
    (sent,) = fake.sent
    assert "reasoning_config" not in sent.get("additionalModelRequestFields", {})


_ANSWER = MagicMock()


def _refusal(provider: str) -> UnsupportedParameterError:
    return UnsupportedParameterError("reasoning_effort", provider)


@pytest.mark.asyncio
async def test_a_level_a_reasoning_model_lacks_is_still_refused(created: Any) -> None:
    llm = MagicMock(
        acompletion=AsyncMock(side_effect=_refusal("gemini")), amessages=AsyncMock(side_effect=_refusal("gemini"))
    )
    created.side_effect = lambda *a, **k: llm

    with pytest.raises(UnsupportedParameterError):
        await acompletion(model="gemini:gemini-2.5-pro", messages=[], reasoning_effort="none")
    with pytest.raises(UnsupportedParameterError):
        await amessages(model="gemini:gemini-2.5-pro", messages=[], max_tokens=64, thinking={"type": "disabled"})

    llm.acompletion.assert_awaited_once()
    llm.amessages.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_cohere_model_without_reasoning_is_served_without_it(created: Any) -> None:
    llm = MagicMock(acompletion=AsyncMock(side_effect=[_refusal("cohere"), _ANSWER]))
    created.side_effect = lambda *a, **k: llm

    assert await acompletion(model="cohere:command-r", messages=[], reasoning_effort="low") is _ANSWER

    first, second = llm.acompletion.await_args_list
    assert first.kwargs["reasoning_effort"] == "low"
    assert "reasoning_effort" not in second.kwargs


@pytest.mark.asyncio
async def test_a_format_beside_a_dropped_effort_is_kept(created: Any) -> None:
    llm = MagicMock(amessages=AsyncMock(side_effect=[_refusal("bedrock"), _ANSWER]))
    created.side_effect = lambda *a, **k: llm
    output_format = {"format": {"type": "json_schema", "schema": _SCHEMA}, "effort": "high"}

    result = await amessages(
        model=_QWEN_ON_BEDROCK,
        provider="bedrock",
        messages=[],
        max_tokens=64,
        thinking={"type": "adaptive"},
        output_format=output_format,
    )

    assert result is _ANSWER
    second = llm.amessages.await_args_list[1].kwargs
    assert "thinking" not in second
    assert second["output_format"] == {"format": {"type": "json_schema", "schema": _SCHEMA}}


@pytest.mark.asyncio
async def test_together_through_messages_is_served_without_thinking(created: Any) -> None:
    response = httpx2.Response(400, request=httpx2.Request("POST", "https://proxy.example"))
    rejection = BadRequestError(_TOGETHER_REJECTION, response=response, body={"message": _TOGETHER_REJECTION})
    llm = MagicMock(amessages=AsyncMock(side_effect=[rejection, _ANSWER]))
    created.side_effect = lambda *a, **k: llm

    assert await amessages(model="openai:alias", messages=[], max_tokens=64, thinking={"type": "adaptive"}) is _ANSWER
    assert "thinking" not in llm.amessages.await_args_list[1].kwargs


@pytest.mark.asyncio
async def test_a_failed_retry_reports_its_own_error(created: Any) -> None:
    limited = RateLimitError("slow down", provider_name="bedrock")
    llm = MagicMock(amessages=AsyncMock(side_effect=[_refusal("bedrock"), limited]))
    created.side_effect = lambda *a, **k: llm

    with pytest.raises(RateLimitError) as raised:
        await amessages(
            model=_QWEN_ON_BEDROCK, provider="bedrock", messages=[], max_tokens=64, thinking={"type": "adaptive"}
        )

    assert raised.value is limited
    assert raised.value.__context__ is None


def _refused_field(field: str, code: str = "ValidationException") -> ClientError:
    message = f"This model doesn't support the {field} field. Remove {field} and try again."
    response: Any = {"Error": {"Code": code, "Message": message}, "ResponseMetadata": {"HTTPStatusCode": 400}}
    return ClientError(response, "Converse")


class _BedrockRefusing(_FakeBedrock):
    """Refuses one unsupported ``inferenceConfig`` field per call, as Converse does."""

    def __init__(self, *fields: str) -> None:
        super().__init__()
        self.fields = fields
        self.refused: list[str] = []

    def _check(self, request: dict[str, Any]) -> None:
        for field in self.fields:
            if field in request.get("inferenceConfig", {}):
                self.refused.append(field)
                raise _refused_field(field)

    def converse(self, **request: Any) -> dict[str, Any]:
        self._check(request)
        return super().converse(**request)

    def converse_stream(self, **request: Any) -> dict[str, Any]:
        self._check(request)
        return super().converse_stream(**request)


_GROK_ON_BEDROCK = "us.xai.grok-4.7"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("unified", [False, True])
async def test_a_bedrock_model_without_sampling_settings_is_served_without_them(stream: bool, unified: bool) -> None:
    fake = _BedrockRefusing("temperature", "topP")
    target = _bedrock(fake)
    target["client_args"]["unified_exceptions"] = unified

    result = await acompletion(
        model=_GROK_ON_BEDROCK,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.2,
        top_p=0.9,
        stream=stream,
        **target,
    )

    assert await _drained(result, stream)
    assert fake.refused == ["temperature", "topP"]
    (sent,) = fake.sent
    assert sent["inferenceConfig"] == {"maxTokens": 64}


@pytest.mark.asyncio
async def test_a_message_on_such_a_model_loses_only_its_temperature() -> None:
    fake = _BedrockRefusing("temperature")

    await amessages(
        model=_GROK_ON_BEDROCK,
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.2,
        top_p=0.9,
        **_bedrock(fake),
    )

    (sent,) = fake.sent
    assert sent["inferenceConfig"] == {"maxTokens": 64, "topP": 0.9}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_bridged_response_does_not_echo_a_setting_the_model_never_got(stream: bool) -> None:
    fake = _BedrockRefusing("temperature")

    result = await aresponses_via_chat_completions(
        model=_GROK_ON_BEDROCK, input_data="hi", temperature=0.2, top_p=0.9, stream=stream, **_bedrock(fake)
    )

    drained = await _drained(result, stream)
    responses = [event.response for event in drained if hasattr(event, "response")] if stream else [drained]
    assert responses
    assert {(response.temperature, response.top_p) for response in responses} == {(None, 0.9)}


@pytest.mark.asyncio
async def test_a_refused_stop_sequence_is_still_refused() -> None:
    fake = _BedrockRefusing("stopSequences")

    with pytest.raises(ClientError):
        await acompletion(
            model=_QWEN_ON_BEDROCK,
            messages=[{"role": "user", "content": "hi"}],
            stop=["END"],
            temperature=0.2,
            **_bedrock(fake),
        )

    assert fake.refused == ["stopSequences"]
    assert fake.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "kwargs"),
    [
        (_refused_field("temperature"), {}),
        (_refused_field("temperature", code="ThrottlingException"), {"temperature": 0.2}),
    ],
)
async def test_other_bedrock_errors_are_not_retried(created: Any, error: ClientError, kwargs: dict[str, Any]) -> None:
    llm = MagicMock(acompletion=AsyncMock(side_effect=error))
    created.side_effect = lambda *a, **k: llm

    with pytest.raises(ClientError):
        await acompletion(model=_GROK_ON_BEDROCK, provider="bedrock", messages=[], **kwargs)

    llm.acompletion.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("include", "kept"),
    [
        (
            ["reasoning.encrypted_content", "message.output_text.logprobs"],
            {"include": ["message.output_text.logprobs"]},
        ),
        (["reasoning.encrypted_content"], {}),
    ],
)
async def test_a_native_response_together_refuses_is_served_without_reasoning(
    created: Any, include: list[str], kept: dict[str, Any]
) -> None:
    response = httpx2.Response(400, request=httpx2.Request("POST", "https://proxy.example"))
    rejection = BadRequestError(_TOGETHER_REJECTION, response=response, body={"message": _TOGETHER_REJECTION})
    llm = MagicMock(aresponses=AsyncMock(side_effect=[rejection, _ANSWER]))
    created.side_effect = lambda *a, **k: llm

    result = await aresponses(
        model="openai:alias",
        input_data="hi",
        temperature=0.2,
        reasoning={"effort": "low"},
        include=include,
    )

    assert result is _ANSWER
    llm.aresponses.assert_awaited_with(model="alias", input_data="hi", temperature=0.2, **kept)
