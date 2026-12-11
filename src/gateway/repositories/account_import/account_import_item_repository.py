"""Data access for the ledger of what account imports created. Flushes, never commits."""

import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Never

from sqlalchemy import delete, select, tuple_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.account_import_exceptions import AccountImportConflictError
from gateway.models.account_import import AccountImportItem
from gateway.repositories.base_repository import BaseRepository

# A long list of pairs fails the statement: PostgreSQL runs out of stack expanding it, and asyncpg
# refuses more than 32,767 parameters (two a pair).
_LOOKUP_CHUNK = 1_000


@dataclass(frozen=True)
class ImportedItem:
    """One source item an import created, and what it became."""

    source_kind: str
    source_id: str
    target_id: str


class AccountImportItemRepository(BaseRepository[AccountImportItem, Never, Never]):
    """Repository for ``account_import_items`` rows."""

    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, AccountImportItem)

    async def imported_targets(
        self, organization_id: uuid.UUID, source: str, keys: Collection[tuple[str, str]]
    ) -> dict[tuple[str, str], str]:
        """What earlier imports created from these ``(source_kind, source_id)`` items, by item."""
        pairs = list(keys)
        targets: dict[tuple[str, str], str] = {}
        for start in range(0, len(pairs), _LOOKUP_CHUNK):
            result = await self.db.execute(
                select(AccountImportItem.source_kind, AccountImportItem.source_id, AccountImportItem.target_id).where(
                    AccountImportItem.organization_id == organization_id,
                    AccountImportItem.source == source,
                    tuple_(AccountImportItem.source_kind, AccountImportItem.source_id).in_(
                        pairs[start : start + _LOOKUP_CHUNK]
                    ),
                )
            )
            targets.update({(kind, source_id): target_id for kind, source_id, target_id in result.all()})
        return targets

    async def forget(self, organization_id: uuid.UUID, source: str, keys: Sequence[tuple[str, str]]) -> None:
        """Delete what the ledger holds for these ``(source_kind, source_id)`` items."""
        for start in range(0, len(keys), _LOOKUP_CHUNK):
            await self.db.execute(
                delete(AccountImportItem).where(
                    AccountImportItem.organization_id == organization_id,
                    AccountImportItem.source == source,
                    tuple_(AccountImportItem.source_kind, AccountImportItem.source_id).in_(
                        keys[start : start + _LOOKUP_CHUNK]
                    ),
                )
            )

    async def record(
        self, *, run_id: uuid.UUID, organization_id: uuid.UUID, source: str, items: Sequence[ImportedItem]
    ) -> None:
        """Stage what an import created, in one flush.

        Raises:
            AccountImportConflictError: another import created one of these items first.
        """
        self.db.add_all(
            [
                AccountImportItem(
                    run_id=run_id,
                    organization_id=organization_id,
                    source=source,
                    source_kind=item.source_kind,
                    source_id=item.source_id,
                    target_id=item.target_id,
                )
                for item in items
            ]
        )
        try:
            await self.db.flush()
        except IntegrityError:
            raise AccountImportConflictError from None
