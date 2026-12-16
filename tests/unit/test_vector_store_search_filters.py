"""OpenAI's search filters translated onto any-vector's model, and the search request's own checks."""

from typing import Any

import pytest
from pydantic import ValidationError

from any_vector import And, Eq, In, Or, and_, eq, in_, or_
from gateway.exceptions.vector_stores_exceptions import VectorStoreSearchRefusedError
from gateway.schemas.vector_stores import VectorStoreSearchRequest
from gateway.services.vector_stores import _search
from gateway.services.vector_stores._filters import (
    MAX_FILTER_COMPARISONS,
    MAX_FILTER_DEPTH,
    MAX_IN_VALUES,
    string_keys,
    translate_filter,
)


def _translate(filters: dict[str, Any]) -> Any:
    request = VectorStoreSearchRequest.model_validate({"query": "q", "filters": filters})
    assert request.filters is not None
    return translate_filter(request.filters)


def _refusal(filters: dict[str, Any]) -> str:
    with pytest.raises(VectorStoreSearchRefusedError) as raised:
        _translate(filters)
    return str(raised.value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("docs", eq("team", "docs")), (2026, eq("team", 2026)), (True, eq("team", True)), (False, eq("team", False))],
)
def test_eq_keeps_the_values_type(value: Any, expected: Eq) -> None:
    translated = _translate({"type": "eq", "key": "team", "value": value})
    assert translated == expected
    assert type(translated.value) is type(value)


def test_type_defaults_to_eq() -> None:
    assert _translate({"key": "team", "value": "docs"}) == eq("team", "docs")


@pytest.mark.parametrize(
    ("values", "expected"), [(["a", "b"], in_("team", ["a", "b"])), ([1, 2, 3], in_("team", [1, 2, 3]))]
)
def test_in_translates_strings_and_integers(values: list[Any], expected: In) -> None:
    assert _translate({"type": "in", "key": "team", "value": values}) == expected


@pytest.mark.parametrize("operator", ["ne", "gt", "gte", "lt", "lte", "nin"])
def test_operators_any_vector_cannot_express_are_refused_by_name(operator: str) -> None:
    value: Any = ["a"] if operator == "nin" else 3
    message = _refusal({"type": operator, "key": "year", "value": value})
    assert f"'{operator}'" in message
    assert "not supported" in message


def test_a_refusal_deep_in_a_compound_names_where_it_sits() -> None:
    message = _refusal(
        {
            "type": "and",
            "filters": [
                {"type": "eq", "key": "team", "value": "docs"},
                {
                    "type": "or",
                    "filters": [{"type": "eq", "key": "a", "value": 1}, {"type": "gt", "key": "year", "value": 1}],
                },
            ],
        }
    )
    assert message.startswith("filters.filters[1].filters[1]:")
    assert "'gt'" in message


def test_compounds_nest() -> None:
    translated = _translate(
        {
            "type": "and",
            "filters": [
                {"type": "eq", "key": "team", "value": "docs"},
                {
                    "type": "or",
                    "filters": [{"key": "year", "value": 2025}, {"type": "in", "key": "year", "value": [2026]}],
                },
            ],
        }
    )
    assert translated == and_(eq("team", "docs"), or_(eq("year", 2025), in_("year", [2026])))
    assert isinstance(translated, And)
    assert isinstance(translated.clauses[1], Or)


@pytest.mark.parametrize(
    ("filters", "words"),
    [
        ({"type": "eq", "key": "score", "value": 0.5}, "decimal"),
        ({"type": "eq", "key": "team", "value": ["a"]}, "use 'in'"),
        ({"type": "in", "key": "team", "value": "a"}, "list"),
        ({"type": "in", "key": "team", "value": []}, "at least one"),
        ({"type": "in", "key": "team", "value": ["a", 1]}, "all strings or all integers"),
        ({"type": "in", "key": "team", "value": [1.5]}, "decimal"),
        ({"type": "eq", "key": "has.dot", "value": "a"}, "'has.dot'"),
        ({"type": "eq", "key": "1leading_digit", "value": "a"}, "'1leading_digit'"),
    ],
)
def test_values_and_keys_any_vector_refuses_are_400s(filters: dict[str, Any], words: str) -> None:
    assert words in _refusal(filters)


def test_nesting_is_bounded() -> None:
    node: dict[str, Any] = {"type": "eq", "key": "a", "value": 1}
    for _ in range(MAX_FILTER_DEPTH):
        node = {"type": "and", "filters": [node]}
    assert "nest" in _refusal(node)


def test_comparisons_are_bounded() -> None:
    filters = [{"type": "eq", "key": "a", "value": n} for n in range(MAX_FILTER_COMPARISONS + 1)]
    assert "at most" in _refusal({"type": "or", "filters": filters})
    assert _translate({"type": "or", "filters": filters[:MAX_FILTER_COMPARISONS]}) is not None


@pytest.mark.parametrize(
    "filters",
    [
        {"type": "and", "filters": []},
        {"type": "xor", "filters": [{"key": "a", "value": 1}]},
        {"type": "regex", "key": "a", "value": "x"},
        {"type": "eq", "key": "a"},
        {"type": "eq", "value": "a"},
        {"type": "eq", "key": "", "value": "a"},
        {"type": "eq", "key": "a", "value": {"nested": 1}},
        {"type": "in", "key": "a", "value": [True, False]},
        {"type": "eq", "key": "a", "value": "x", "extra": 1},
        {"type": "and", "filters": [{"key": "a", "value": 1}], "key": "a"},
    ],
)
def test_bad_shapes_are_refused_by_the_schema(filters: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        VectorStoreSearchRequest.model_validate({"query": "q", "filters": filters})


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_num_results", 0), ("max_num_results", 51), ("ranking_options", {"score_threshold": 1.5})],
)
def test_openai_bounds_hold(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        VectorStoreSearchRequest.model_validate({"query": "q", field: value})


def test_a_query_is_one_string() -> None:
    assert _search.query_text("hello") == "hello"
    assert _search.query_text(["hello"]) == "hello"
    with pytest.raises(VectorStoreSearchRefusedError, match="one string"):
        _search.query_text(["a", "b"])
    with pytest.raises(VectorStoreSearchRefusedError, match="one string"):
        _search.query_text([])
    with pytest.raises(VectorStoreSearchRefusedError, match="blank"):
        _search.query_text("   ")


def test_fetch_limits_grow_and_stop_at_the_bound() -> None:
    assert _search._fetch_limits(10) == [20, 80, _search.MAX_FETCH]
    assert _search._fetch_limits(50) == [100, _search.MAX_FETCH]
    assert _search._fetch_limits(1) == [2, 8, _search.MAX_FETCH]
    assert max(_search._fetch_limits(50)) == _search.MAX_FETCH


def test_in_takes_at_most_its_bound_of_values() -> None:
    values = [str(n) for n in range(MAX_IN_VALUES)]
    assert _translate({"type": "in", "key": "team", "value": values}) == in_("team", values)
    message = _refusal({"type": "in", "key": "team", "value": [*values, "one more"]})
    assert f"at most {MAX_IN_VALUES} values" in message


def test_a_query_is_bounded_in_length() -> None:
    assert _search.query_text("x" * _search.MAX_QUERY_CHARS)
    with pytest.raises(VectorStoreSearchRefusedError, match=f"at most {_search.MAX_QUERY_CHARS} characters"):
        _search.query_text("x" * (_search.MAX_QUERY_CHARS + 1))


@pytest.mark.parametrize("ranker", ["auto", "none", "default-2024-11-15"])
def test_every_openai_ranker_reads_as_the_databases_order(ranker: str) -> None:
    _search._check_options(_search.SearchOptions(ranker=ranker))
    with pytest.raises(VectorStoreSearchRefusedError, match="ranker"):
        _search._check_options(_search.SearchOptions(ranker="something-else"))


def test_string_keys_names_the_attributes_compared_with_text_only() -> None:
    asked = {
        "type": "or",
        "filters": [
            {"type": "eq", "key": "team", "value": "docs"},
            {"type": "eq", "key": "year", "value": 2026},
            {"type": "eq", "key": "draft", "value": True},
            {"type": "and", "filters": [{"type": "in", "key": "lang", "value": ["en", "fr"]}]},
        ],
    }
    assert string_keys(_translate(asked)) == {"team", "lang"}
    assert string_keys(None) == frozenset()
