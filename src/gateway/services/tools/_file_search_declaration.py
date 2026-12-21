"""Reading a request's file search declaration, in the gateway's words or OpenAI's.

``otari_file_search`` always runs in the gateway. OpenAI's own ``file_search``
runs there too when the stores it names are Otari's, which no provider holds;
admission decides that, and one naming OpenAI's stores is left for OpenAI.

Everything the search runs with comes from this declaration: the stores, the
filter, the count and the ranking. The model only ever supplies a query.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gateway.exceptions.tools_exceptions import FileSearchDeclarationError
from gateway.services.tools._file_search_seam import (
    DEFAULT_MAX_NUM_RESULTS,
    DEFAULT_RANKER,
    FileSearchOptions,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

# Not a member of ``Tool``: that enum lists the built-in tools in BUILTIN_TOOLS,
# and file search is admitted on its own path instead.
FILE_SEARCH_TOOL_NAME = "otari_file_search"
# OpenAI's own type for the tool.
OPENAI_FILE_SEARCH_TYPE = "file_search"
FILE_SEARCH_TYPES = frozenset({FILE_SEARCH_TOOL_NAME, OPENAI_FILE_SEARCH_TYPE})

# OpenAI's range for max_num_results.
MAX_NUM_RESULTS = 50
# How many stores one declaration may name. Every store costs one query embedding per call.
MAX_VECTOR_STORES = 10
_MAX_STORE_ID_CHARS = 64
# The rankers OpenAI names. Otari does not re-rank, so each means the database's own order.
_RANKERS = frozenset({DEFAULT_RANKER, "none", "default-2024-11-15"})
_COMPARISONS = frozenset({"eq", "ne", "gt", "gte", "lt", "lte", "in", "nin"})
_COMPOUNDS = frozenset({"and", "or"})
# How deep and how wide a filter may be, so a declaration cannot make the check itself expensive.
_MAX_FILTER_DEPTH = 8
_MAX_FILTER_NODES = 64


@dataclass(frozen=True)
class FileSearchDeclaration:
    """A request's file search, as it declared it: which stores, and how to search them."""

    entry: Mapping[str, Any]
    store_ids: tuple[str, ...]
    options: FileSearchOptions


# The most distinct ids one request's OpenAI ``file_search`` declarations are looked up by, in one query.
MAX_LOOKUP_IDS_PER_REQUEST = 1_000
# The ranking options a declaration may set; ``hybrid_search`` is named only to be refused.
_RANKING_KEYS = frozenset({"ranker", "score_threshold", "hybrid_search"})


def declares_file_search(entry: object) -> bool:
    """Whether a ``tools[]`` entry declares file search, in either vocabulary."""
    if not isinstance(entry, dict):
        return False
    kind = entry.get("type")
    return isinstance(kind, str) and kind in FILE_SEARCH_TYPES


def declares_openai_file_search(entry: object) -> bool:
    """Whether a ``tools[]`` entry is OpenAI's own ``file_search``, which may name OpenAI's stores."""
    return isinstance(entry, dict) and entry.get("type") == OPENAI_FILE_SEARCH_TYPE


def listed_store_ids(entry: Mapping[str, Any]) -> tuple[str, ...] | None:
    """The distinct ids an OpenAI ``file_search`` declaration lists, or None where it lists none Otari could hold.

    Collecting stops one past ``MAX_LOOKUP_IDS_PER_REQUEST``, which is enough for admission to refuse the request.
    """
    value = entry.get("vector_store_ids")
    if not isinstance(value, list):
        return None
    ids: dict[str, None] = {}
    for item in value:
        if _could_name_a_store(item):
            ids[item] = None
            if len(ids) > MAX_LOOKUP_IDS_PER_REQUEST:
                break
    return tuple(ids) or None


def _could_name_a_store(value: object) -> bool:
    """Whether ``value`` could be a store id at all, so one that could not never reaches a query.

    Every store id is printable ASCII, and PostgreSQL refuses a NUL in a text
    parameter (the files repository's ``could_name_a_file`` rule).
    """
    return isinstance(value, str) and 0 < len(value) <= _MAX_STORE_ID_CHARS and value.isascii() and value.isprintable()


def read_file_search_declaration(
    tools: list[dict[str, Any]] | None,
) -> tuple[FileSearchDeclaration | None, list[dict[str, Any]] | None]:
    """The request's file search declaration, and its other tools without it.

    Raises:
        FileSearchDeclarationError: more than one declaration, or one that is malformed.
    """
    found = [entry for entry in tools or [] if declares_file_search(entry)]
    if not found:
        return None, tools
    if len(found) > 1:
        raise FileSearchDeclarationError("declare it once, with every vector store it searches")
    entry = found[0]
    remaining = [tool for tool in tools or [] if tool is not entry]
    declaration = FileSearchDeclaration(
        entry=entry,
        store_ids=_store_ids(entry.get("vector_store_ids")),
        options=FileSearchOptions(
            max_num_results=_max_num_results(entry.get("max_num_results")),
            filters=_filters(entry.get("filters")),
            **_ranking(entry.get("ranking_options")),
        ),
    )
    return declaration, remaining or None


def _store_ids(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise FileSearchDeclarationError("vector_store_ids must list at least one vector store")
    ids: dict[str, None] = {}
    for item in value:
        if not _could_name_a_store(item):
            raise FileSearchDeclarationError("each vector_store_ids entry must be a vector store id")
        ids[item] = None
        if len(ids) > MAX_VECTOR_STORES:
            raise FileSearchDeclarationError(f"vector_store_ids may name at most {MAX_VECTOR_STORES} vector stores")
    return tuple(ids)


def _max_num_results(value: object) -> int:
    if value is None:
        return DEFAULT_MAX_NUM_RESULTS
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_NUM_RESULTS:
        raise FileSearchDeclarationError(f"max_num_results must be an integer from 1 to {MAX_NUM_RESULTS}")
    return value


def _ranking(value: object) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise FileSearchDeclarationError("ranking_options must be an object")
    unknown = sorted(str(key) for key in value if key not in _RANKING_KEYS)
    if unknown:
        raise FileSearchDeclarationError(
            f"ranking_options.{unknown[0]} is not a ranking option; send ranker or score_threshold"
        )
    if value.get("hybrid_search") is not None:
        raise FileSearchDeclarationError("ranking_options.hybrid_search weights are not supported")
    ranking: dict[str, Any] = {}
    ranker = value.get("ranker")
    if ranker is not None:
        if not isinstance(ranker, str) or ranker not in _RANKERS:
            raise FileSearchDeclarationError(
                f"ranking_options.ranker {ranker!r} is not supported; send auto, none or default-2024-11-15"
            )
        ranking["ranker"] = ranker
    threshold = value.get("score_threshold")
    if threshold is not None:
        # A comparison, unlike math.isfinite, takes an int of any size; NaN and infinities fail it too.
        if isinstance(threshold, bool) or not isinstance(threshold, int | float) or not 0 <= threshold <= 1:
            raise FileSearchDeclarationError("ranking_options.score_threshold must be a number from 0 to 1")
        ranking["score_threshold"] = float(threshold)
    return ranking


def _filters(value: object) -> Mapping[str, Any] | None:
    if value is None:
        return None
    nodes = [0]
    _check_filter(value, depth=1, nodes=nodes)
    assert isinstance(value, dict)
    return value


def _check_filter(value: object, *, depth: int, nodes: list[int]) -> None:
    """Hold ``value`` to OpenAI's filter shape. Which operators a search serves is the search's own answer."""
    nodes[0] += 1
    if depth > _MAX_FILTER_DEPTH or nodes[0] > _MAX_FILTER_NODES:
        raise FileSearchDeclarationError("filters is nested too deeply or names too many conditions")
    if not isinstance(value, dict):
        raise FileSearchDeclarationError("filters must be an object")
    kind = value.get("type")
    if not isinstance(kind, str):
        kind = None
    if kind in _COMPOUNDS:
        children = value.get("filters")
        if not isinstance(children, list) or not children:
            raise FileSearchDeclarationError(f"an {kind!r} filter must list the filters it joins")
        for child in children:
            _check_filter(child, depth=depth + 1, nodes=nodes)
        return
    if kind not in _COMPARISONS:
        raise FileSearchDeclarationError(
            "a filter's type must be a comparison (eq, ne, gt, gte, lt, lte, in, nin), and, or or"
        )
    if not isinstance(value.get("key"), str) or not value["key"]:
        raise FileSearchDeclarationError("a comparison filter must name the attribute key it compares")
    compared = value.get("value")
    scalars = compared if isinstance(compared, list) else [compared]
    if (kind in ("in", "nin")) != isinstance(compared, list) or not all(
        isinstance(item, str | int | float | bool) for item in scalars
    ):
        raise FileSearchDeclarationError(
            "a comparison filter's value must be a string, number or boolean, and a list for in and nin"
        )
