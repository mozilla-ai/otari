"""OpenAI's search filters translated onto any-vector's filter model.

any-vector serves ``eq``, ``in_``, ``and_`` and ``or_``. OpenAI's ``ne``, ``gt``,
``gte``, ``lt``, ``lte`` and ``nin`` have no faithful translation there (a
negation or a range would need operators the library does not have), so they
are refused with a message naming the operator and where it sits, never
approximated. Floats are refused as ``eq`` and ``in`` values, as any-vector
refuses them, since equality on a float is not reliable.

A key is a file attribute as ingestion stored it on each chunk: the attribute's
own name, with its value's type kept, so ``{"key": "year", "value": 2026}``
matches a file whose ``year`` attribute is the integer 2026 and not the string
``"2026"``.
"""

from collections.abc import Callable

from any_vector import And, Eq, Filter, In, Or, and_, eq, in_, or_
from gateway.exceptions.vector_stores_exceptions import VectorStoreSearchRefusedError
from gateway.schemas.vector_stores import ComparisonFilter, CompoundFilter, SearchFilter

# How deep compound filters may nest, and how many comparisons one filter may hold.
MAX_FILTER_DEPTH = 8
MAX_FILTER_COMPARISONS = 64
# The most values one ``in`` takes. Each is a term the database matches, and a filter is sent with every
# over-fetch round; 100 covers picking files or teams by hand while keeping a request's filter small.
MAX_IN_VALUES = 100

_UNSUPPORTED = frozenset({"ne", "gt", "gte", "lt", "lte", "nin"})


class _Budget:
    def __init__(self) -> None:
        self.comparisons = 0


def translate_filter(search_filter: SearchFilter) -> Filter:
    """The any-vector filter that selects what ``search_filter`` does.

    Raises:
        VectorStoreSearchRefusedError: an operator, value or shape any-vector cannot express, naming it.
    """
    return _translate(search_filter, path="filters", depth=1, budget=_Budget())


def string_keys(search_filter: Filter | None) -> set[str]:
    """The keys ``search_filter`` compares with text, the only kind of value a database index for them holds."""
    if isinstance(search_filter, Eq):
        return {search_filter.key} if isinstance(search_filter.value, str) else set()
    if isinstance(search_filter, In):
        return {search_filter.key} if any(isinstance(value, str) for value in search_filter.values) else set()
    if isinstance(search_filter, And | Or):
        return {key for clause in search_filter.clauses for key in string_keys(clause)}
    return set()


def _translate(node: SearchFilter, *, path: str, depth: int, budget: _Budget) -> Filter:
    if depth > MAX_FILTER_DEPTH:
        raise VectorStoreSearchRefusedError(f"{path}: filters nest at most {MAX_FILTER_DEPTH} levels deep")
    if isinstance(node, CompoundFilter):
        clauses = [
            _translate(child, path=f"{path}.filters[{index}]", depth=depth + 1, budget=budget)
            for index, child in enumerate(node.filters)
        ]
        return and_(*clauses) if node.type == "and" else or_(*clauses)
    return _comparison(node, path=path, budget=budget)


def _comparison(node: ComparisonFilter, *, path: str, budget: _Budget) -> Filter:
    budget.comparisons += 1
    if budget.comparisons > MAX_FILTER_COMPARISONS:
        raise VectorStoreSearchRefusedError(f"a filter holds at most {MAX_FILTER_COMPARISONS} comparisons")
    if node.type in _UNSUPPORTED:
        raise VectorStoreSearchRefusedError(
            f"{path}: the filter operator {node.type!r} is not supported; supported operators are eq and in, "
            "joined by and or or"
        )
    value = node.value
    if node.type == "eq":
        if isinstance(value, list):
            raise VectorStoreSearchRefusedError(f"{path}: 'eq' takes one value; use 'in' for a list")
        if isinstance(value, float):
            raise VectorStoreSearchRefusedError(f"{path}: 'eq' cannot compare a decimal number")
        return _built(lambda: eq(node.key, value), node.key, path)
    if not isinstance(value, list) or not value:
        raise VectorStoreSearchRefusedError(f"{path}: 'in' takes a list of at least one value")
    if len(value) > MAX_IN_VALUES:
        raise VectorStoreSearchRefusedError(f"{path}: 'in' takes at most {MAX_IN_VALUES} values")
    if any(isinstance(item, float) for item in value):
        raise VectorStoreSearchRefusedError(f"{path}: 'in' cannot compare decimal numbers")
    strings = all(isinstance(item, str) for item in value)
    integers = all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    if not (strings or integers):
        raise VectorStoreSearchRefusedError(f"{path}: 'in' takes all strings or all integers")
    return _built(lambda: in_(node.key, value), node.key, path)  # type: ignore[arg-type]


def _built(build: Callable[[], Filter], key: str, path: str) -> Filter:
    """Build the clause, turning any-vector's refusal of the key into a 400 that names it."""
    try:
        return build()
    except ValueError:
        raise VectorStoreSearchRefusedError(
            f"{path}: {key!r} is not a key search can filter on: a file attribute name is a letter or underscore, "
            "then letters, digits or underscores"
        ) from None
