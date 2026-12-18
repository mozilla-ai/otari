"""Which of OpenAI's search filters are served, and the search request's own checks."""

from typing import Any

import pytest
from pydantic import ValidationError

from gateway.exceptions.vector_stores_exceptions import VectorStoreSearchRefusedError
from gateway.schemas.vector_stores import VectorStoreSearchRequest
from gateway.services.vector_stores import _search
from gateway.services.vector_stores._filters import (
    MAX_FILTER_COMPARISONS,
    MAX_FILTER_DEPTH,
    MAX_IN_VALUES,
    check_filter,
)


def _check(filters: dict[str, Any]) -> None:
    request = VectorStoreSearchRequest.model_validate({"query": "q", "filters": filters})
    assert request.filters is not None
    check_filter(request.filters)


def _refusal(filters: dict[str, Any]) -> str:
    with pytest.raises(VectorStoreSearchRefusedError) as raised:
        _check(filters)
    return str(raised.value)


@pytest.mark.parametrize(
    "filters",
    [
        {"key": "team", "value": "docs"},
        {"type": "eq", "key": "year", "value": 2026},
        {"type": "eq", "key": "draft", "value": False},
        {"type": "eq", "key": "score", "value": 0.5},
        {"type": "eq", "key": "has.dot", "value": "a"},
        {"type": "in", "key": "team", "value": ["a", 1, 1.5]},
        {"type": "or", "filters": [{"key": "a", "value": 1}, {"type": "and", "filters": [{"key": "b", "value": "c"}]}]},
    ],
)
def test_every_kind_of_value_and_name_passes(filters: dict[str, Any]) -> None:
    _check(filters)


@pytest.mark.parametrize("operator", ["ne", "gt", "gte", "lt", "lte", "nin"])
def test_other_operators_are_refused_by_name(operator: str) -> None:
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


@pytest.mark.parametrize(
    ("filters", "words"),
    [
        ({"type": "eq", "key": "team", "value": ["a"]}, "use 'in'"),
        ({"type": "in", "key": "team", "value": "a"}, "list"),
        ({"type": "in", "key": "team", "value": []}, "at least one"),
    ],
)
def test_a_value_the_operator_does_not_take_is_a_400(filters: dict[str, Any], words: str) -> None:
    assert words in _refusal(filters)


def test_compounds_nest_up_to_their_bound() -> None:
    node: dict[str, Any] = {"type": "eq", "key": "a", "value": 1}
    for _ in range(MAX_FILTER_DEPTH):
        node = {"type": "and", "filters": [node]}
    _check(node)
    assert "at most 7 levels" in _refusal({"type": "and", "filters": [node]})


@pytest.mark.parametrize("value", [2**53, -(2**53), 2**60, 1152921504606847000, 1.152921504606847e18, 10**400, -1e300])
def test_a_number_no_database_compares_exactly_is_refused(value: float) -> None:
    assert "too large" in _refusal({"type": "eq", "key": "a", "value": value})
    assert "too large" in _refusal({"type": "in", "key": "a", "value": [1, value]})


@pytest.mark.parametrize("value", [2**53 - 1, 1 - 2**53, float(2**53 - 1), 1e-50])
def test_the_largest_and_smallest_numbers_pass(value: float) -> None:
    _check({"type": "eq", "key": "a", "value": value})


@pytest.mark.parametrize("query", ["a\ud800", "\ude00", ["a\ud800"], "a\x00"])
def test_a_query_holding_text_that_cannot_be_encoded_is_refused(query: Any) -> None:
    with pytest.raises(ValidationError):
        VectorStoreSearchRequest.model_validate({"query": query})


def test_comparisons_are_bounded() -> None:
    filters = [{"type": "eq", "key": "a", "value": n} for n in range(MAX_FILTER_COMPARISONS + 1)]
    assert "at most" in _refusal({"type": "or", "filters": filters})
    _check({"type": "or", "filters": filters[:MAX_FILTER_COMPARISONS]})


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
        {"type": "eq", "key": "a\x00b", "value": "x"},
        {"type": "eq", "key": "a\ud800", "value": "x"},
        {"type": "eq", "key": "a", "value": "\x00"},
        {"type": "in", "key": "a", "value": ["\ud800"]},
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
    _check({"type": "in", "key": "team", "value": values})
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


def test_a_string_longer_than_any_attribute_holds_is_refused() -> None:
    _check({"type": "eq", "key": "a", "value": "x" * 512})
    assert "512" in _refusal({"type": "eq", "key": "a", "value": "x" * 513})
    assert "512" in _refusal({"type": "in", "key": "a", "value": ["b", "x" * 513]})


@pytest.mark.parametrize("value", [-4.462095865269502e-308, 5e-324, 9.99e-51, -1e-300])
def test_a_number_nearer_to_zero_than_any_database_compares_exactly_is_refused(value: float) -> None:
    assert "1e-50" in _refusal({"type": "eq", "key": "a", "value": value})
    assert "1e-50" in _refusal({"type": "in", "key": "a", "value": [1, value]})


@pytest.mark.parametrize("value", [0, 0.0, -0.0, 1e-50, -1e-50, 0.1])
def test_zero_and_numbers_from_1e_minus_50_are_accepted(value: float) -> None:
    _check({"type": "eq", "key": "a", "value": value})
