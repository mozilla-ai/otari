import uuid
from collections import defaultdict
from collections.abc import Collection, Sequence
from typing import Any, Never, cast

from sqlalchemy import CursorResult, inspect, select, update
from sqlalchemy.exc import IntegrityError

from gateway.core.database import database_refusal
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.providers import HostedProviderRegion
from gateway.repositories.base_repository import BaseRepository

_SLUG_CONSTRAINT = "uq_hosted_provider_regions_provider_slug"
_UNIQUE_VIOLATION = frozenset({"23505", "SQLITE_CONSTRAINT_UNIQUE"})


class HostedRegionConflict(Exception):
    """Raised in place of IntegrityError because the service that maps it may not import a database
    library.
    """

    def __init__(self, slug: str) -> None:
        super().__init__(slug)
        self.slug = slug


class HostedProviderRegionRepository(BaseRepository[HostedProviderRegion, Never, Never]):
    def __init__(self, uow: UnitOfWork):
        super().__init__(uow, HostedProviderRegion)

    async def list_for_provider(self, provider_id: uuid.UUID, *, fresh: bool = False) -> list[HostedProviderRegion]:
        """fresh overwrites what the session already holds, for a caller that just locked the
        provider.
        """
        statement = (
            select(HostedProviderRegion)
            .where(HostedProviderRegion.hosted_provider_id == provider_id)
            .order_by(HostedProviderRegion.position, HostedProviderRegion.slug)
        )
        if fresh:
            statement = statement.execution_options(populate_existing=True)
        result = await self.db.execute(statement)
        return list(result.scalars().all())

    async def list_for_providers(
        self, provider_ids: Collection[uuid.UUID], *, fresh: bool = False
    ) -> dict[uuid.UUID, list[HostedProviderRegion]]:
        """fresh overwrites what the session already holds, for a caller re-reading after a change
        another request made.
        """
        if not provider_ids:
            return {}
        statement = (
            select(HostedProviderRegion)
            .where(HostedProviderRegion.hosted_provider_id.in_(provider_ids))
            .order_by(HostedProviderRegion.position, HostedProviderRegion.slug)
        )
        if fresh:
            statement = statement.execution_options(populate_existing=True)
        result = await self.db.execute(statement)
        regions: dict[uuid.UUID, list[HostedProviderRegion]] = defaultdict(list)
        for row in result.scalars().all():
            regions[row.hosted_provider_id].append(row)
        return dict(regions)

    async def list_for_providers_detached(
        self, provider_ids: Collection[uuid.UUID]
    ) -> dict[uuid.UUID, list[HostedProviderRegion]]:
        columns = [attribute.key for attribute in inspect(HostedProviderRegion).column_attrs]
        return {
            provider_id: [HostedProviderRegion(**{column: getattr(row, column) for column in columns}) for row in rows]
            for provider_id, rows in (await self.list_for_providers(provider_ids)).items()
        }

    async def list_encrypted(self) -> Sequence[HostedProviderRegion]:
        result = await self.db.execute(
            select(HostedProviderRegion).where(
                (HostedProviderRegion.encrypted_api_key.is_not(None))
                | (HostedProviderRegion.encrypted_client_args.is_not(None))
            )
        )
        return result.scalars().all()

    async def swap_ciphertexts(
        self,
        row_id: uuid.UUID,
        *,
        expected: tuple[str | None, str | None],
        replacement: tuple[str | None, str | None],
    ) -> bool:
        """A conditional UPDATE, so an edit committed while a rotation ran is not overwritten."""
        key, client_args = expected
        result = cast(
            CursorResult[Any],
            await self.db.execute(
                update(HostedProviderRegion)
                .where(
                    HostedProviderRegion.id == row_id,
                    HostedProviderRegion.encrypted_api_key.is_(None)
                    if key is None
                    else HostedProviderRegion.encrypted_api_key == key,
                    HostedProviderRegion.encrypted_client_args.is_(None)
                    if client_args is None
                    else HostedProviderRegion.encrypted_client_args == client_args,
                )
                .values(encrypted_api_key=replacement[0], encrypted_client_args=replacement[1])
                .execution_options(synchronize_session=False)
            ),
        )
        return result.rowcount == 1

    async def insert(self, **fields: Any) -> HostedProviderRegion:
        row = HostedProviderRegion(**fields)
        self.db.add(row)
        try:
            await self.db.flush()
        except IntegrityError as exc:
            code, constraint = database_refusal(exc)
            # SQLite names no constraint, but the pair is the table's only unique one
            # besides the generated primary key.
            if code not in _UNIQUE_VIOLATION or constraint not in (_SLUG_CONSTRAINT, None):
                raise
            raise HostedRegionConflict(row.slug) from exc
        await self.db.refresh(row)
        return row

    async def save(self, row: HostedProviderRegion) -> HostedProviderRegion:
        self.db.add(row)
        await self.db.flush()
        await self.db.refresh(row)
        return row

    async def flush(self) -> None:
        await self.db.flush()

    async def delete_row(self, row: HostedProviderRegion) -> None:
        await self.db.delete(row)
        await self.db.flush()
