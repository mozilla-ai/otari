"""Which of OpenAI's search filters Otari serves, checked before a search reads or charges anything.

``eq`` and ``in``, joined by ``and`` and ``or``, are matched against the
attributes Otari records for each file (``attributes_match`` in the
repositories). OpenAI's ``ne``, ``gt``, ``gte``, ``lt``, ``lte`` and ``nin`` are
refused with a message naming the operator and where it sits.
"""

from gateway.exceptions.vector_stores_exceptions import VectorStoreSearchRefusedError
from gateway.schemas.vector_stores import ComparisonFilter, CompoundFilter, SearchFilter

# How deep compound filters may nest, how many comparisons one filter may hold, and the most values one ``in`` takes.
# Every value is a bound parameter, three for a number, and PostgreSQL's protocol takes 32,767 in one statement.
MAX_FILTER_DEPTH = 8
MAX_FILTER_COMPARISONS = 64
MAX_IN_VALUES = 100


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
    if depth > MAX_FILTER_DEPTH:
        raise VectorStoreSearchRefusedError(f"{path}: filters nest at most {MAX_FILTER_DEPTH} levels deep")
    if isinstance(node, CompoundFilter):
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
