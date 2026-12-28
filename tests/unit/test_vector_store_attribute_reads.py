"""How often a filtered read of a store's files reads each file's attributes on PostgreSQL.

PostgreSQL computes an expression once each time a query names it, and reading
attributes there respells the whole JSON text, so a filter of 64 comparisons
that names it in each would read a 110 KB value 64 times per file.
"""

from types import SimpleNamespace
from typing import Any, cast

import pytest
from sqlalchemy.dialects import postgresql

from gateway.repositories.vector_stores.vector_store_file_repository import VectorStoreFileRepository
from gateway.schemas.vector_stores import ComparisonFilter, CompoundFilter

_FILTER = CompoundFilter(type="or", filters=[ComparisonFilter(key=f"k{n}", value="v") for n in range(64)])


class _Session:
    """Keeps the statements it is asked to run, answering each with no rows."""

    def __init__(self) -> None:
        self.statements: list[str] = []

    def get_bind(self) -> Any:
        return SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))

    async def execute(self, statement: Any) -> Any:
        self.statements.append(str(statement.compile(dialect=cast(Any, postgresql).dialect())))
        return _NoRows()


class _NoRows(list[Any]):
    def scalars(self) -> list[Any]:
        return []


@pytest.mark.parametrize("read", ["published", "published_among"])
@pytest.mark.asyncio
async def test_a_filtered_read_reads_each_files_attributes_once(read: str) -> None:
    session = _Session()
    files = VectorStoreFileRepository(cast(Any, session))
    if read == "published":
        await files.published("vs_1", 1, matching=_FILTER, after=None, limit=500)
    else:
        await files.published_among("vs_1", {"file-1", "file-2"}, 1, matching=_FILTER)
    (statement,) = session.statements
    # Five respellings in one chain, written once.
    assert statement.count("replace(") == 5
    assert statement.count("->") == 64
