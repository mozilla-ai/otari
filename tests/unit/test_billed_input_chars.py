"""Unit tests for the billed-input sizing a budget hold reads a request with."""

from __future__ import annotations

from typing import Any

from gateway.api.routes._helpers import billed_input_chars


class _OpenBody:
    """A request body that takes undeclared fields, as ``ResponsesRequest`` does."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


class _ChatBody(_OpenBody):
    """A body that keeps its undeclared fields aside, as ``ChatCompletionRequest`` does."""

    def __init__(self, extra: dict[str, Any], **fields: Any) -> None:
        super().__init__(**fields)
        self._extra = extra

    @property
    def extra_fields(self) -> dict[str, Any]:
        return dict(self._extra)


def test_a_declared_field_is_sized_where_it_is_set() -> None:
    body = _OpenBody(tools="[{'type': 'function'}]", tool_choice=None)

    assert billed_input_chars(body, ("tools", "tool_choice")) == len("[{'type': 'function'}]")


def test_a_field_the_body_kept_aside_is_sized_from_there() -> None:
    """Chat's undeclared fields reach the provider, so a hold prices them; the declared value wins."""
    body = _ChatBody({"functions": "[{'name': 'x'}]", "tools": "set aside"})

    assert billed_input_chars(body, ("functions",)) == len("[{'name': 'x'}]")
    assert billed_input_chars(body, ("tools",)) == len("set aside")


def test_a_body_carrying_an_extra_fields_field_of_its_own_is_not_mistaken_for_the_lookup() -> None:
    """Responses accepts undeclared fields, so ``extra_fields`` can arrive as a value of any type.

    Reading it as the mapping Chat keeps aside would raise before admission rather than size the request.
    """
    body = _OpenBody(extra_fields="x", tools=None)

    assert billed_input_chars(body, ("tools", "tool_choice")) == 0
