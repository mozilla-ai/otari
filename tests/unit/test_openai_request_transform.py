"""The OpenAI SDK's request transform is skipped only where it would return the body unchanged."""

from datetime import date
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from openai import omit
from openai._utils import _transform
from openai._utils._transform import PropertyInfo
from openai.types.chat import ChatCompletionMessage, completion_create_params
from openai.types.responses import response_create_params
from typing_extensions import Annotated, Iterable, Required, TypedDict

from gateway.services.providers import _openai_request_transform as shortcut


def _chat_body() -> dict[str, Any]:
    return {
        "model": "gpt-4o-mini",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Read the file."}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ],
        "stream": True,
        "temperature": 0.2,
        "max_tokens": omit,
    }


class _Aliased(TypedDict, total=False):
    card_id: Required[Annotated[str, PropertyInfo(alias="cardID")]]
    born: Annotated[date, PropertyInfo(format="iso8601")]
    tags: Iterable[str]


@pytest.mark.asyncio
async def test_a_plain_chat_body_skips_the_walk_and_matches_the_sdk() -> None:
    body = _chat_body()
    expected = await shortcut._sdk_transform(body, completion_create_params.CompletionCreateParamsStreaming)

    with patch.object(shortcut, "_sdk_transform", AsyncMock()) as sdk:
        result = await shortcut._async_transform(body, completion_create_params.CompletionCreateParamsStreaming)

    sdk.assert_not_called()
    assert result == expected
    assert "max_tokens" not in result


@pytest.mark.asyncio
async def test_a_plain_responses_body_skips_the_walk_and_matches_the_sdk() -> None:
    body = {
        "model": "gpt-4o-mini",
        "input": [
            {"role": "user", "content": "Read the file."},
            {"type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "print(1)"},
        ],
        "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}, "strict": False}],
        "stream": True,
        "instructions": omit,
    }
    expected = await shortcut._sdk_transform(body, response_create_params.ResponseCreateParamsStreaming)

    with patch.object(shortcut, "_sdk_transform", AsyncMock()) as sdk:
        result = await shortcut._async_transform(body, response_create_params.ResponseCreateParamsStreaming)

    sdk.assert_not_called()
    assert result == expected


@pytest.mark.asyncio
async def test_a_body_holding_a_model_goes_to_the_sdk_which_dumps_it() -> None:
    body = _chat_body()
    body["messages"].append(ChatCompletionMessage(role="assistant", content="Done."))

    result = await shortcut._async_transform(body, completion_create_params.CompletionCreateParamsStreaming)

    assert result == await shortcut._sdk_transform(body, completion_create_params.CompletionCreateParamsStreaming)
    assert result["messages"][-1] == {"role": "assistant", "content": "Done."}


@pytest.mark.asyncio
async def test_an_aliased_or_formatted_type_goes_to_the_sdk() -> None:
    result = await shortcut._async_transform({"card_id": "c_1", "born": date(2000, 1, 2)}, _Aliased)

    assert result == {"cardID": "c_1", "born": "2000-01-02"}
    assert shortcut._rewrites(_Aliased)


@pytest.mark.asyncio
async def test_a_non_list_iterable_goes_to_the_sdk_which_lists_it() -> None:
    result = await shortcut._async_transform({"card_id": "c_1", "tags": ("a", "b")}, _Aliased)

    assert result == {"cardID": "c_1", "tags": ["a", "b"]}


@pytest.mark.asyncio
async def test_a_body_for_a_type_that_is_not_a_typeddict_goes_to_the_sdk() -> None:
    body = {"key": "value", "skip": omit}

    with patch.object(shortcut, "_sdk_transform", AsyncMock(return_value=body)) as sdk:
        result = await shortcut._async_transform(body, dict[str, object])

    sdk.assert_awaited_once()
    assert result is body


def test_the_sdk_marks_no_rewrite_the_shortcut_does_not_check_for() -> None:
    # A field added here may be a rewrite _rewrites does not know about.
    assert set(vars(PropertyInfo())) == {"alias", "format", "format_template", "discriminator"}


@pytest.mark.asyncio
async def test_the_sdk_entry_point_skips_the_walk_once_installed() -> None:
    import gateway.services.providers._provider_clients  # noqa: F401

    with patch.object(_transform, "_async_transform_recursive", AsyncMock()) as walk:
        result = await _transform.async_maybe_transform(
            _chat_body(), completion_create_params.CompletionCreateParamsStreaming
        )

    walk.assert_not_called()
    assert result is not None and "max_tokens" not in result
