"""Which of OpenAI's search filters Otari serves, checked before a search reads or charges anything.

``eq`` and ``in``, joined by ``and`` and ``or``, are matched against the
attributes Otari records for each file (``attributes_match`` in the
repositories). OpenAI's ``ne``, ``gt``, ``gte``, ``lt``, ``lte`` and ``nin`` are
refused with a message naming the operator and where it sits.
"""

from gateway.exceptions.vector_stores_exceptions import VectorStoreSearchRefusedError
from gateway.schemas.vector_stores import MAX_ATTRIBUTE_VALUE_CHARS, ComparisonFilter, CompoundFilter, SearchFilter

# How many ``and`` and ``or`` may sit one inside another, how many comparisons one filter may hold, and the most
# values one ``in`` takes.
MAX_FILTER_DEPTH = 7
MAX_FILTER_COMPARISONS = 64
MAX_IN_VALUES = 100
# Every whole number below this is exact as a float. From it on, SQLite rounds where PostgreSQL does not, so the two
# would match different files.
_NUMBER_BOUND = 2**53
# Nearer to 0 than this, SQLite reads some numbers as their neighbor, so two different numbers would match each other.
# A JSON number too small for a float has already been read as 0, and matches 0 on both databases.
_NUMBER_FLOOR = 1e-50


def check_filter(search_filter: SearchFilter) -> None:
    """Refuse a filter search does not serve.

    Raises:
        VectorStoreSearchRefusedError: an operator, a value or a size that is not served, naming it.
    """
    comparisons = _check(search_filter, path="filters", depth=1)
    if comparisons > MAX_FILTER_COMPARISONS:
        raise VectorStoreSearchRefusedError(f"a filter holds at most {MAX_FILTER_COMPARISONS} comparisons")


def _check(node: SearchFilter, *, path: str, depth: int) -> int:
    """Check ``node`` and return how many comparisons it holds."""
    if isinstance(node, CompoundFilter):
        if depth > MAX_FILTER_DEPTH:
            raise VectorStoreSearchRefusedError(f"{path}: 'and' and 'or' nest at most {MAX_FILTER_DEPTH} levels deep")
        return sum(
            _check(child, path=f"{path}.filters[{index}]", depth=depth + 1) for index, child in enumerate(node.filters)
        )
    _check_comparison(node, path)
    return 1


def _check_comparison(node: ComparisonFilter, path: str) -> None:
    if node.type == "eq":
        if isinstance(node.value, list):
            raise VectorStoreSearchRefusedError(f"{path}: 'eq' takes one value; use 'in' for a list")
    elif node.type == "in":
        if not isinstance(node.value, list) or not node.value:
            raise VectorStoreSearchRefusedError(f"{path}: 'in' takes a list of at least one value")
        if len(node.value) > MAX_IN_VALUES:
            raise VectorStoreSearchRefusedError(f"{path}: 'in' takes at most {MAX_IN_VALUES} values")
    else:
        raise VectorStoreSearchRefusedError(
            f"{path}: the filter operator {node.type!r} is not supported; supported operators are eq and in, "
            "joined by and or or"
        )
    values = node.value if isinstance(node.value, list) else [node.value]
    if any(isinstance(value, str) and len(value) > MAX_ATTRIBUTE_VALUE_CHARS for value in values):
        raise VectorStoreSearchRefusedError(
            f"{path}: a string is at most {MAX_ATTRIBUTE_VALUE_CHARS} characters, as no attribute holds a longer one"
        )
    if any(isinstance(value, int | float) and abs(value) >= _NUMBER_BOUND for value in values):
        raise VectorStoreSearchRefusedError(f"{path}: a number is too large; it must be under 2^53 either side of 0")
    if any(isinstance(value, float) and 0 < abs(value) < _NUMBER_FLOOR for value in values):
        raise VectorStoreSearchRefusedError(f"{path}: a number other than 0 must be at least 1e-50 either side of 0")
