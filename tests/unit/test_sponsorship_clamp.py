"""What a request on sponsored terms is held to."""

from typing import Any

import pytest

from gateway.api.routes._sponsorship import clamp_output_cap
from gateway.services.tools import Dialect

CAP = 1024


@pytest.mark.parametrize(
    ("dialect", "field"),
    [(Dialect.CHAT, "max_tokens"), (Dialect.MESSAGES, "max_tokens"), (Dialect.RESPONSES, "max_output_tokens")],
)
def test_the_cap_is_set_when_none_was_asked_and_lowered_when_more_was(dialect: Dialect, field: str) -> None:
    assert clamp_output_cap({}, CAP, dialect)[field] == CAP
    assert clamp_output_cap({field: CAP * 4}, CAP, dialect)[field] == CAP


def test_a_smaller_ask_stands() -> None:
    assert clamp_output_cap({"max_tokens": 100}, CAP, Dialect.CHAT)["max_tokens"] == 100


@pytest.mark.parametrize("asked", ["4000", 4000.5, True, [], {"n": 1}])
def test_an_ask_that_is_not_a_token_count_is_replaced_by_the_cap(asked: Any) -> None:
    assert clamp_output_cap({"max_output_tokens": asked}, CAP, Dialect.RESPONSES)["max_output_tokens"] == CAP


def test_a_request_on_no_terms_comes_back_untouched() -> None:
    kwargs = {"max_tokens": 9, "thinking": {"type": "enabled", "budget_tokens": 5}}

    assert clamp_output_cap(kwargs, None, Dialect.MESSAGES) is kwargs


def test_a_messages_thinking_budget_the_cap_could_fall_under_is_dropped() -> None:
    kwargs = {"max_tokens": 8000, "thinking": {"type": "enabled", "budget_tokens": 4096}, "temperature": 0.2}

    clamped = clamp_output_cap(kwargs, CAP, Dialect.MESSAGES)

    assert clamped == {"max_tokens": CAP, "temperature": 0.2}
    assert "thinking" in kwargs


@pytest.mark.parametrize("dialect", [Dialect.CHAT, Dialect.RESPONSES, Dialect.MESSAGES])
def test_a_thinking_budget_is_dropped_whatever_the_wire_format(dialect: Dialect) -> None:
    assert "thinking" not in clamp_output_cap({"thinking": {"budget_tokens": 1}}, CAP, dialect)


@pytest.mark.parametrize(
    ("asked", "held"),
    [
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "high"),
        ("max", "high"),
        ("auto", None),
        ("", None),
        (3, None),
        (None, None),
        (["high"], None),
    ],
)
def test_a_reasoning_effort_is_read_on_the_forced_models_scale_or_dropped(asked: Any, held: str | None) -> None:
    clamped = clamp_output_cap({"reasoning_effort": asked, "temperature": 0.2}, CAP, Dialect.CHAT)

    assert clamped.get("reasoning_effort") == held
    assert ("reasoning_effort" in clamped) is (held is not None)
    assert clamped["temperature"] == 0.2


def test_a_responses_reasoning_object_keeps_only_an_effort_the_scale_holds_and_its_encrypted_include_goes() -> None:
    kwargs = {
        "reasoning": {"effort": "minimal", "summary": "auto"},
        "include": ["reasoning.encrypted_content", "message.output_text.logprobs"],
    }

    clamped = clamp_output_cap(kwargs, CAP, Dialect.RESPONSES)

    assert clamped["reasoning"] == {"effort": "low"}
    assert clamped["include"] == ["message.output_text.logprobs"]
    assert kwargs["reasoning"] == {"effort": "minimal", "summary": "auto"}


def test_a_responses_reasoning_object_with_no_effort_the_scale_holds_is_dropped_whole() -> None:
    clamped = clamp_output_cap(
        {"reasoning": {"summary": "auto"}, "include": ["reasoning.encrypted_content"]}, CAP, Dialect.RESPONSES
    )

    assert clamped == {"max_output_tokens": CAP}


def test_a_messages_effort_is_read_on_the_scale_and_the_rest_of_its_output_format_stands() -> None:
    clamped = clamp_output_cap(
        {"output_format": {"effort": "max", "type": "json_schema"}, "thinking": {"type": "adaptive"}},
        CAP,
        Dialect.MESSAGES,
    )

    assert clamped == {"output_format": {"effort": "high", "type": "json_schema"}, "max_tokens": CAP}
    assert clamp_output_cap({"output_format": {"effort": "auto"}}, CAP, Dialect.MESSAGES) == {"max_tokens": CAP}


def test_a_request_on_no_terms_keeps_every_reasoning_field() -> None:
    kwargs = {"reasoning_effort": "none", "reasoning": {"effort": "none"}, "include": ["reasoning.encrypted_content"]}

    assert clamp_output_cap(kwargs, None, Dialect.CHAT) is kwargs
