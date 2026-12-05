"""Unit tests for the request-side inputs a policy's router reads.

The header contract (``Otari-Router`` and ``Otari-Conversation-Id``) is everything
routing reads about a request, so a change here is a change in routing behavior
for every endpoint at once. Also the prompt flattening guardrails read.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from gateway.api.routes._helpers import opening_digest, routing_opted_out, routing_signal


def _request(headers: dict[str, str]) -> Request:
    """A real Starlette Request carrying just the given headers."""
    raw = [(key.lower().encode(), value.encode()) for key, value in headers.items()]
    return Request({"type": "http", "headers": raw})


# -- the Otari-Router opt-out ----------------------------------------------


@pytest.mark.parametrize("value", ["off", "OFF", "Off", "false", "0", "no", "none", "disabled"])
def test_off_values_opt_out(value: str) -> None:
    assert routing_opted_out(_request({"Otari-Router": value})) is True


@pytest.mark.parametrize("value", ["on", "ON", "true", "1", "yes", "auto", "default"])
def test_on_values_keep_routing(value: str) -> None:
    assert routing_opted_out(_request({"Otari-Router": value})) is False


def test_absent_header_keeps_routing() -> None:
    assert routing_opted_out(_request({})) is False


def test_surrounding_whitespace_is_tolerated() -> None:
    assert routing_opted_out(_request({"Otari-Router": "  off  "})) is True


def test_invalid_value_raises_400() -> None:
    # Ignoring an unrecognized value would leave a client believing it had opted
    # out of routing when it had not.
    with pytest.raises(HTTPException) as exc:
        routing_opted_out(_request({"Otari-Router": "maybe"}))
    assert exc.value.status_code == 400
    assert "Otari-Router" in exc.value.detail


# -- the conversation id ---------------------------------------------------


def test_the_conversation_id_is_extracted_and_trimmed() -> None:
    signal = routing_signal(_request({"Otari-Conversation-Id": "  conv-42  ", "Otari-Router": "off"}))
    assert signal.conversation_id == "conv-42"
    assert signal.opted_out is True


@pytest.mark.parametrize("headers", [{}, {"Otari-Conversation-Id": ""}, {"Otari-Conversation-Id": "   "}])
def test_an_absent_or_blank_conversation_id_is_none(headers: dict[str, str]) -> None:
    # Blank is treated as absent rather than keying on an empty identity.
    assert routing_signal(_request(headers)).conversation_id is None


def test_a_blank_prompt_cache_key_is_none() -> None:
    assert routing_signal(_request({}), prompt_cache_key="").prompt_cache_key is None
    assert routing_signal(_request({}), prompt_cache_key="run-1").prompt_cache_key == "run-1"


# -- the opening digest ------------------------------------------------------


def _chat(*later: dict[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": [{"type": "text", "text": "Fix the bug.", "cache_control": {"type": "ephemeral"}}]},
        *later,
    ]


def test_later_turns_share_the_opening_digest() -> None:
    first = opening_digest(None, _chat())
    later = opening_digest(
        None, _chat({"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks"})
    )
    assert first is not None
    assert first == later


def test_a_moved_cache_breakpoint_keeps_the_digest() -> None:
    moved = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Fix the bug."}]
    assert opening_digest(None, moved) == opening_digest(None, _chat())


def test_another_task_or_prompt_changes_the_digest() -> None:
    other_task = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Add a test."}]
    other_prompt = [{"role": "system", "content": "You review code."}, {"role": "user", "content": "Fix the bug."}]
    assert (
        len({opening_digest(None, _chat()), opening_digest(None, other_task), opening_digest(None, other_prompt)}) == 3
    )


def test_separate_instructions_read_like_a_system_message() -> None:
    assert opening_digest("You are a coding agent.", [{"role": "user", "content": "Fix the bug."}]) == opening_digest(
        None, _chat()
    )
    assert opening_digest("You are a coding agent.", "Fix the bug.") == opening_digest(None, _chat())


_IMAGE_ONLY = [
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,AAAA"},
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }
]


@pytest.mark.parametrize(
    "items",
    [
        None,
        [],
        [{"role": "system", "content": "Only instructions."}],
        "",
        "   ",
        ["not a dict"],
        _IMAGE_ONLY,
        [{"role": "user", "content": [{"type": "text", "text": ""}, {"type": "text", "text": ""}]}],
    ],
)
def test_nothing_to_open_with_has_no_digest(items: object) -> None:
    assert opening_digest(None, items) is None
