from collections.abc import Collection, Sequence
from typing import Any, cast

from pydantic import BaseModel
from sqlalchemy import CursorResult, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.settings.tools import MAX_LIST_SEARCH_TOOLS
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.tools import SearchToolCredential
from gateway.repositories.base_repository import BaseRepository


class SearchToolConflict(Exception):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class SearchToolRepository(BaseRepository[SearchToolCredential, BaseModel, BaseModel]):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, SearchToolCredential)

    async def list_committed(self) -> Sequence[SearchToolCredential]:
        """populate_existing: sessions use expire_on_commit=False, so a row still in the identity
        map would come back with its loaded values.
        """
        stmt = select(SearchToolCredential).execution_options(populate_existing=True)
        return (await self.db.execute(stmt)).scalars().all()

    async def list_by_kind(
        self, kind: str, *, skip: int = 0, limit: int = MAX_LIST_SEARCH_TOOLS
    ) -> tuple[Sequence[SearchToolCredential], bool]:
        """Return a page in name order and whether more rows follow it."""
        stmt = (
            select(SearchToolCredential)
            .where(SearchToolCredential.kind == kind)
            .order_by(SearchToolCredential.name)
            .offset(skip)
            .limit(limit + 1)
        )
        rows = (await self.db.execute(stmt)).scalars().all()
        return rows[:limit], len(rows) > limit

    async def count_by_kind(self, kind: str) -> int:
        stmt = select(func.count()).select_from(SearchToolCredential).where(SearchToolCredential.kind == kind)
        return (await self.db.execute(stmt)).scalar_one()

    async def stored_names_among(self, kind: str, *, names: Collection[str]) -> set[str]:
        """Return matching stored names for ``kind``, regardless of the listing cap."""
        if not names:
            return set()
        stmt = select(SearchToolCredential.name).where(
            SearchToolCredential.kind == kind, SearchToolCredential.name.in_(list(names))
        )
        return set((await self.db.execute(stmt)).scalars().all())

    async def get_for_update(self, name: str) -> SearchToolCredential | None:
        stmt = select(SearchToolCredential).where(SearchToolCredential.name == name).with_for_update()
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def insert(self, **fields: Any) -> SearchToolCredential:
        row = SearchToolCredential(**fields)
        self.db.add(row)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            raise SearchToolConflict(row.name) from exc
        await self.db.refresh(row)
        return row

    async def list_encrypted(self) -> Sequence[SearchToolCredential]:
        """A keyless backend still holds sealed options, so a row is included on either ciphertext."""
        stmt = select(SearchToolCredential).where(
            SearchToolCredential.encrypted_api_key.is_not(None) | SearchToolCredential.encrypted_options.is_not(None)
        )
        return (await self.db.execute(stmt)).scalars().all()

    async def swap_ciphertexts(
        self, name: str, *, expected: tuple[str | None, str | None], replacement: tuple[str | None, str | None]
    ) -> bool:
        """A conditional UPDATE, so an edit committed while a rotation ran is not overwritten."""
        key, options = expected
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                update(SearchToolCredential)
                .where(
                    SearchToolCredential.name == name,
                    SearchToolCredential.encrypted_api_key.is_(None)
                    if key is None
                    else SearchToolCredential.encrypted_api_key == key,
                    SearchToolCredential.encrypted_options.is_(None)
                    if options is None
                    else SearchToolCredential.encrypted_options == options,
                )
                .values(encrypted_api_key=replacement[0], encrypted_options=replacement[1])
                .execution_options(synchronize_session=False)
            ),
        )
        return result.rowcount == 1
