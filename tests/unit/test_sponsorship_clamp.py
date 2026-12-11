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


@pytest.mark.parametrize("dialect", [Dialect.CHAT, Dialect.RESPONSES])
def test_only_a_messages_request_loses_a_field_named_thinking(dialect: Dialect) -> None:
    assert "thinking" in clamp_output_cap({"thinking": {"budget_tokens": 1}}, CAP, dialect)
