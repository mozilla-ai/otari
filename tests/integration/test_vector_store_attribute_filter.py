"""A search filter selects the same files on SQLite and on PostgreSQL, comparing values by type.

The predicate is run against a table of its own holding one JSON column, so the
two databases are asked exactly the same questions.
"""

import asyncio
from collections.abc import Iterator
from itertools import product
from typing import Any

import pytest
from sqlalchemy import JSON, Column, MetaData, String, Table, insert, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from gateway.core.sql import readable_json
from gateway.repositories.vector_stores.vector_store_file_repository import attributes_match
from gateway.schemas.vector_stores import ComparisonFilter, CompoundFilter, SearchFilter

_PROBE = Table("attribute_filter_probe", MetaData(), Column("id", String, primary_key=True), Column("attributes", JSON))

# Each group holds one value, written every way it can be. Nothing in one group equals anything in another.
_SAME: list[list[Any]] = [
    ["docs"],
    ["Docs"],
    [""],
    ["1"],
    ["1.0"],
    ["true"],
    ["null"],
    [1, 1.0],
    [0, 0.0, -0.0],
    [-1, -1.0],
    [2026],
    [0.1],
    [0.1 + 0.2],
    [1e-7],
    [10**16, 1e16],
    [2**53, float(2**53)],
    [2**53 + 1],
    [2**63 - 1],
    [1 - 2**63],
    [True],
    [False],
    ["é"],
    ['a "quoted" word'],
    ["back\\slash"],
    ["\U0001f600"],
    ["line\nbreak\t/"],
]
_KEYS = ["team", "has.dot", "two words", "é", 'q"uote', "back\\slash", "$dollar", "[0]", "0", "\U0001f600", "a[0]", "'"]


class _Written(str):
    """The JSON text of a row some other writer stored, kept as it is."""


async def _selected(
    engine: AsyncEngine, rows: dict[str, Any], filters: dict[str, SearchFilter]
) -> dict[str, list[str]]:
    async with engine.connect() as connection:
        await connection.run_sync(_PROBE.metadata.create_all)
        try:
            written = {name: value for name, value in rows.items() if isinstance(value, _Written)}
            ordinary = [{"id": name, "attributes": value} for name, value in rows.items() if name not in written]
            if ordinary:
                await connection.execute(insert(_PROBE), ordinary)
            for name, value in written.items():
                await connection.execute(
                    text("INSERT INTO attribute_filter_probe (id, attributes) VALUES (:id, CAST(:json AS JSON))")
                    if engine.dialect.name == "postgresql"
                    else text("INSERT INTO attribute_filter_probe (id, attributes) VALUES (:id, :json)"),
                    {"id": name, "json": str(value)},
                )
            return {
                name: sorted(
                    (
                        await connection.execute(
                            select(_PROBE.c.id).where(
                                attributes_match(
                                    engine.dialect.name,
                                    readable_json(engine.dialect.name, _PROBE.c.attributes),
                                    search_filter,
                                )
                            )
                        )
                    ).scalars()
                )
                for name, search_filter in filters.items()
            }
        finally:
            await connection.rollback()


@pytest.fixture(params=["sqlite", "postgresql"])
def database(request: pytest.FixtureRequest) -> Iterator[str]:
    if request.param == "sqlite":
        yield "sqlite+aiosqlite:///:memory:"
        return
    url: str = request.getfixturevalue("postgres_url")
    yield "postgresql+asyncpg://" + url.split("://", 1)[1]


def _select(database: str, rows: dict[str, Any], filters: dict[str, SearchFilter]) -> dict[str, list[str]]:
    async def run() -> dict[str, list[str]]:
        engine = create_async_engine(database)
        try:
            return await _selected(engine, rows, filters)
        finally:
            await engine.dispose()

    return asyncio.run(run())


def _eq(key: str, value: Any) -> ComparisonFilter:
    return ComparisonFilter(key=key, type="eq", value=value)


def _in(key: str, *values: Any) -> ComparisonFilter:
    return ComparisonFilter(key=key, type="in", value=list(values))


def test_eq_compares_every_value_by_type_and_numbers_by_what_they_are_worth(database: str) -> None:
    values = [(group, value) for group, members in enumerate(_SAME) for value in members]
    rows = {f"{index:03}": {"k": value} for index, (_group, value) in enumerate(values)}
    filters: dict[str, SearchFilter] = {f"{index:03}": _eq("k", value) for index, (_group, value) in enumerate(values)}

    found = _select(database, rows, filters)

    for (asked, (group, value)), (stored, (other, held)) in product(enumerate(values), enumerate(values)):
        assert (f"{stored:03}" in found[f"{asked:03}"]) == (group == other), (value, held)


def test_in_matches_any_of_its_values_and_takes_types_together(database: str) -> None:
    rows = {"text": {"k": "1"}, "number": {"k": 1}, "true": {"k": True}, "decimal": {"k": 0.5}, "other": {"k": "x"}}
    found = _select(
        database,
        rows,
        {"texts": _in("k", "1", "x"), "numbers": _in("k", 1, 0.5), "both": _in("k", "1", 1), "none": _in("k", 7)},
    )
    assert found == {
        "texts": ["other", "text"],
        "numbers": ["decimal", "number"],
        "both": ["number", "text"],
        "none": [],
    }


def test_a_file_without_the_attribute_matches_no_comparison_on_it(database: str) -> None:
    rows = {"none": None, "empty": {}, "other": {"other": "x"}, "has": {"k": "x"}, "nested name": {"a": "k"}}
    missing_or_other = CompoundFilter(type="or", filters=[_eq("k", "x"), _eq("other", "x")])
    missing_and_other = CompoundFilter(type="and", filters=[_eq("k", "x"), _eq("other", "x")])
    found = _select(
        database,
        rows,
        {"eq": _eq("k", "x"), "in": _in("k", "x", "y"), "or": missing_or_other, "and": missing_and_other},
    )
    # Absent is not a value: it fails the comparison, so ``or`` still matches on the other one and ``and`` cannot.
    assert found == {"eq": ["has"], "in": ["has"], "or": ["has", "other"], "and": []}


def test_compounds_nest(database: str) -> None:
    rows = {
        f"{team}-{year}-{draft}": {"team": team, "year": year, "draft": draft}
        for team, year, draft in product(("docs", "ops"), (2025, 2026), (True, False))
    }
    asked = CompoundFilter(
        type="and",
        filters=[
            _eq("draft", False),
            CompoundFilter(
                type="or",
                filters=[
                    _eq("team", "ops"),
                    CompoundFilter(type="and", filters=[_eq("year", 2026), _in("team", "docs")]),
                ],
            ),
        ],
    )
    assert _select(database, rows, {"asked": asked})["asked"] == ["docs-2026-False", "ops-2025-False", "ops-2026-False"]


def test_any_attribute_name_can_be_filtered_on(database: str) -> None:
    rows = {f"{index:02}": {key: "x", "decoy": key} for index, key in enumerate(_KEYS)}
    found = _select(database, rows, {f"{index:02}": _eq(key, "x") for index, key in enumerate(_KEYS)})
    assert found == {f"{index:02}": [f"{index:02}"] for index in range(len(_KEYS))}


def test_a_value_is_compared_as_it_decodes_however_it_was_spelled(database: str) -> None:
    spellings = {
        "1.00": _Written('{"k": 1.00}'),
        "1e0": _Written('{"k": 1e0}'),
        "spaces": _Written('  { "k"  :   1  } '),
        "é plain": _Written('{"k": "\u00e9"}'),
        "é escaped": _Written('{"k": "\\u00e9"}'),
        "slash": _Written('{"k": "a\\/b"}'),
        "key escaped": _Written('{"\\u006b": 1}'),
    }
    found = _select(
        database,
        spellings,
        {"one": _eq("k", 1), "text one": _eq("k", "1"), "é": _eq("k", "é"), "slash": _eq("k", "a/b")},
    )
    assert found == {
        "one": ["1.00", "1e0", "key escaped", "spaces"],
        "text one": [],
        "é": ["é escaped", "é plain"],
        "slash": ["slash"],
    }


def test_numbers_past_64_bits_stored_on_a_file_match_no_filter_and_break_none(database: str) -> None:
    rows = {"above": {"k": 2**63 + 1}, "below": {"k": -(2**63) - 1}, "huge": {"k": 10**400}, "fits": {"k": 2**63 - 1}}
    found = _select(database, rows, {"top": _eq("k", 2**63 - 1), "bottom": _eq("k", 1 - 2**63)})
    assert found == {"top": ["fits"], "bottom": []}


def test_a_stored_half_surrogate_breaks_no_filter(database: str) -> None:
    """Text a release before this one took: PostgreSQL stores it as JSON and then cannot read anything in it."""
    half = r"\ud83d"
    rows = {
        "alone": _Written(f'{{"k": "{half}", "team": "docs"}}'),
        "low": _Written(r'{"k": "\ude00", "team": "docs"}'),
        "two highs": _Written(rf'{{"k": "{half}{half}", "team": "docs"}}'),
        "reversed": _Written(r'{"k": "\ude00\ud83d", "team": "docs"}'),
        "in a name": _Written(f'{{"{half}": "x", "team": "docs"}}'),
        "pair": _Written(r'{"k": "\ud83d\ude00", "team": "docs"}'),
        # A backslash and the letters, not an escape.
        "spelled out": _Written(r'{"k": "\\ud83d", "team": "docs"}'),
        "after a backslash": _Written(r'{"k": "\\\ud83d", "team": "docs"}'),
        "spelled out, then low": _Written(r'{"k": "\\ud83d\ude00", "team": "docs"}'),
    }
    found = _select(
        database, rows, {"team": _eq("team", "docs"), "pair": _eq("k", "\U0001f600"), "spelled": _eq("k", r"\ud83d")}
    )
    assert found == {"team": sorted(rows), "pair": ["pair"], "spelled": ["spelled out"]}


def test_the_largest_filter_search_accepts_runs(database: str) -> None:
    asked = CompoundFilter(
        type="or", filters=[_in(f"k{n}", *(float(n * 100 + value) for value in range(100))) for n in range(64)]
    )
    assert _select(database, {"hit": {"k63": 6399}, "miss": {"k63": 1}}, {"asked": asked})["asked"] == ["hit"]
