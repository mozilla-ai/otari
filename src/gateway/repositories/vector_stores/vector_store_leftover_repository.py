import uuid
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, and_, case, delete, false, func, not_, or_, select, true, update

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.vector_stores import VectorDatabaseConnection, VectorStoreLeftover, VectorStoreRemovalDatabase
from gateway.repositories.base_repository import BaseRepository


@dataclass(frozen=True)
class Finished:
    kept_database_id: uuid.UUID | None
    created_by: str | None


@dataclass(frozen=True)
class Held:
    attempts: int
    kept_database_id: uuid.UUID | None


@dataclass(frozen=True)
class RemovalDatabase:
    """Where a removal's chunks are: its kept copy, its connection at the address recorded, or the deployment's."""

    connection_id: uuid.UUID | None
    operator_database: str | None
    kept_database_id: uuid.UUID | None
    provider: str | None
    api_base: str | None


def _on(database: RemovalDatabase) -> ColumnElement[bool]:
    if database.kept_database_id is not None:
        return VectorStoreLeftover.kept_database_id == database.kept_database_id
    if database.connection_id is not None:
        # A connection moved since keeps its records' copy; records made after the move name the new address.
        return and_(
            VectorStoreLeftover.connection_id == database.connection_id,
            VectorStoreLeftover.kept_database_id.is_(None),
            VectorStoreLeftover.api_base.is_not_distinct_from(database.api_base),
        )
    return and_(
        VectorStoreLeftover.connection_id.is_(None), VectorStoreLeftover.operator_database == database.operator_database
    )


def _may_reach(database: RemovalDatabase) -> ColumnElement[bool]:
    """Wider than ``_on``: every record that may lead to the same server, through whichever connection or kept
    copy. A process has one deployment database, whatever name its records give it.
    """
    at_address = and_(
        VectorStoreLeftover.provider == database.provider, VectorStoreLeftover.api_base == database.api_base
    )
    if database.connection_id is None:
        return or_(VectorStoreLeftover.operator_database.is_not(None), at_address)
    if database.api_base is None:
        return VectorStoreLeftover.connection_id == database.connection_id
    return or_(
        at_address,
        and_(VectorStoreLeftover.connection_id == database.connection_id, VectorStoreLeftover.api_base.is_(None)),
    )


def _elsewhere(busy: Collection[RemovalDatabase]) -> list[ColumnElement[bool]]:
    # A comparison with a column that is NULL is NULL, which NOT would keep NULL and so drop the row.
    return [not_(func.coalesce(_may_reach(database), false())) for database in busy]


def _made_for(connection: VectorDatabaseConnection, address: str) -> ColumnElement[bool]:
    """Records made at the connection's address as it is now. One the earlier version wrote, with none recorded,
    counts unless the connection may have moved since: a move or a new key bumps ``revision`` and clears the last
    test, which a test or a model change does not."""
    unmoved: list[ColumnElement[bool]] = [VectorStoreLeftover.removed_at >= connection.updated_at]
    if connection.revision == 0:
        unmoved.append(true())
    if connection.last_probe_at is not None:
        unmoved.append(VectorStoreLeftover.removed_at >= connection.last_probe_at)
    return or_(
        and_(VectorStoreLeftover.api_base == address, VectorStoreLeftover.provider == connection.provider),
        and_(VectorStoreLeftover.api_base.is_(None), or_(*unmoved)),
    )


class VectorStoreLeftoverRepository(BaseRepository[VectorStoreLeftover, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, VectorStoreLeftover)

    async def add(self, **values: Any) -> None:
        self.db.add(VectorStoreLeftover(**values))
        await self.db.flush()

    async def store_was_deleted(self, store_id: str) -> bool:
        result = await self.db.execute(
            select(VectorStoreLeftover.id)
            .where(VectorStoreLeftover.vector_store_id == store_id, VectorStoreLeftover.file_id.is_(None))
            .limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def cancel_former_collections(self, store_id: str) -> None:
        """Of a store being forgotten, whose data stays: while the store stands, a record naming no file and a kept
        database is of a collection left on a former key."""
        result = await self.db.execute(
            delete(VectorStoreLeftover)
            .where(
                VectorStoreLeftover.vector_store_id == store_id,
                VectorStoreLeftover.file_id.is_(None),
                VectorStoreLeftover.kept_database_id.is_not(None),
            )
            .returning(VectorStoreLeftover.kept_database_id)
        )
        await self.erase_unused({kept_id for kept_id in result.scalars() if kept_id is not None})

    async def any_due(self, now: datetime, *, busy: Collection[RemovalDatabase] = ()) -> bool:
        result = await self.db.execute(
            select(VectorStoreLeftover.id).where(VectorStoreLeftover.run_after <= now, *_elsewhere(busy)).limit(1)
        )
        return result.scalar_one_or_none() is not None

    async def any_left(self) -> bool:
        """Whether any removal is still to be done, due or not."""
        result = await self.db.execute(select(VectorStoreLeftover.id).limit(1))
        return result.scalar_one_or_none() is not None

    async def backlog(self, now: datetime) -> tuple[int, datetime | None]:
        """How many records are due and since when the first has been."""
        result = await self.db.execute(
            select(func.count(), func.min(VectorStoreLeftover.run_after)).where(VectorStoreLeftover.run_after <= now)
        )
        count, since = result.one()
        return count, since

    async def addresses_due(self, now: datetime) -> list[tuple[str, str]]:
        """The provider and address, as recorded, of every record due that has one."""
        provider, api_base = VectorStoreLeftover.provider, VectorStoreLeftover.api_base
        result = await self.db.execute(
            select(provider, api_base)
            .where(VectorStoreLeftover.run_after <= now, provider.is_not(None), api_base.is_not(None))
            .distinct()
        )
        return [(name, address) for name, address in result.all() if name is not None and address is not None]

    async def claim_due(
        self,
        now: datetime,
        *,
        held_until: Callable[[int], datetime],
        batch: int = 1,
        busy: Collection[RemovalDatabase] = (),
    ) -> list[VectorStoreLeftover]:
        """The record due longest and, for a file's, up to ``batch`` due file records of its store in all, each with
        ``attempts`` and ``failures`` counted and ``run_after`` pushed to ``held_until(failures)`` so no other
        worker takes it meanwhile; ``attempts`` then fences what this claim records.

        A record that may lead to a ``busy`` database is passed over. One another transaction holds is skipped,
        never waited for. SQLite has no row locks, so there a write that matches no row takes the engine's one
        write lock first.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreLeftover).where(false()))
        for _ in range(3):
            result = await self.db.execute(
                select(VectorStoreLeftover)
                .where(VectorStoreLeftover.run_after <= now, *_elsewhere(busy))
                .order_by(VectorStoreLeftover.run_after, VectorStoreLeftover.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            lead = result.scalar_one_or_none()
            if lead is None:
                return []
            if not await self._claim(lead, now, held_until):
                continue
            claimed = [lead]
            if lead.file_id is not None and batch > 1:
                siblings = await self.db.execute(
                    select(VectorStoreLeftover)
                    .where(
                        VectorStoreLeftover.run_after <= now,
                        VectorStoreLeftover.vector_store_id == lead.vector_store_id,
                        VectorStoreLeftover.file_id.is_not(None),
                        VectorStoreLeftover.kept_database_id.is_not_distinct_from(lead.kept_database_id),
                        VectorStoreLeftover.id != lead.id,
                        *_elsewhere(busy),
                    )
                    .order_by(VectorStoreLeftover.run_after, VectorStoreLeftover.id)
                    .limit(batch - 1)
                    .with_for_update(skip_locked=True)
                )
                claimed.extend([row for row in siblings.scalars().all() if await self._claim(row, now, held_until)])
            return claimed
        return []

    async def _claim(self, row: VectorStoreLeftover, now: datetime, held_until: Callable[[int], datetime]) -> bool:
        claimed = await self.db.execute(
            update(VectorStoreLeftover)
            .where(
                VectorStoreLeftover.id == row.id,
                VectorStoreLeftover.attempts == row.attempts,
                VectorStoreLeftover.run_after <= now,
            )
            .values(attempts=row.attempts + 1, failures=row.failures + 1, run_after=held_until(row.failures + 1))
            .execution_options(synchronize_session=False)
        )
        if getattr(claimed, "rowcount", 0) != 1:
            return False
        await self.db.refresh(row)
        return True

    async def overdue_on(
        self, database: RemovalDatabase, *, now: datetime, removed_before: datetime, excluding: Collection[uuid.UUID]
    ) -> Sequence[VectorStoreLeftover]:
        """The records on that database removed before ``removed_before`` that have failed or been held back and
        are due, so no worker holds a claim on them; none another transaction holds."""
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreLeftover).where(false()))
        result = await self.db.execute(
            select(VectorStoreLeftover)
            .where(
                _on(database),
                VectorStoreLeftover.id.not_in(list(excluding)),
                VectorStoreLeftover.removed_at <= removed_before,
                VectorStoreLeftover.failures > 0,
                VectorStoreLeftover.run_after <= now,
            )
            .order_by(VectorStoreLeftover.id)
            .with_for_update(skip_locked=True)
        )
        return result.scalars().all()

    async def hold_back(
        self, database: RemovalDatabase, *, excluding: Collection[uuid.UUID], until: datetime, failures: int
    ) -> None:
        """Push every other record on that database to ``until`` at the earliest, sharing ``failures``; one another
        transaction holds is left as it is rather than waited for."""
        free = (
            select(VectorStoreLeftover.id)
            .where(
                _on(database),
                VectorStoreLeftover.id.not_in(list(excluding)),
                VectorStoreLeftover.run_after < until,
            )
            .order_by(VectorStoreLeftover.id)
            .with_for_update(skip_locked=True)
        )
        await self.db.execute(
            update(VectorStoreLeftover)
            .where(VectorStoreLeftover.id.in_(free.scalar_subquery()))
            .values(
                run_after=until,
                failures=case((VectorStoreLeftover.failures < failures, failures), else_=VectorStoreLeftover.failures),
            )
            .execution_options(synchronize_session=False)
        )

    async def settle(self, leftover_id: uuid.UUID, attempt: int, values: dict[str, Any]) -> bool:
        result = await self.db.execute(
            update(VectorStoreLeftover)
            .where(VectorStoreLeftover.id == leftover_id, VectorStoreLeftover.attempts == attempt)
            .values(**values)
            .execution_options(synchronize_session=False)
        )
        return getattr(result, "rowcount", 0) == 1

    async def finish(self, leftover_id: uuid.UUID, attempt: int) -> Finished | None:
        """None if another claim took the record since; otherwise the kept copy and creator it had as it went,
        which an account erasure may have cleared since the claim."""
        result = await self.db.execute(
            delete(VectorStoreLeftover)
            .where(VectorStoreLeftover.id == leftover_id, VectorStoreLeftover.attempts == attempt)
            .returning(VectorStoreLeftover.kept_database_id, VectorStoreLeftover.created_by)
        )
        row = result.first()
        return None if row is None else Finished(row[0], row[1])

    async def held(self, leftover_id: uuid.UUID) -> Held | None:
        """The record's claim count and kept copy, held FOR SHARE to the end of the transaction: a connection
        delete or move, which locks the records to point them at a copy, either commits first and is seen, or
        waits, so the connection read next in this transaction is still the one the record was written for. SQLite
        has no row locks, so there a write that matches no row takes the engine's one write lock first."""
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreLeftover).where(false()))
        result = await self.db.execute(
            select(VectorStoreLeftover.attempts, VectorStoreLeftover.kept_database_id)
            .where(VectorStoreLeftover.id == leftover_id)
            .with_for_update(read=True)
        )
        row = result.first()
        return None if row is None else Held(row[0], row[1])

    async def keep_database(
        self, connection: VectorDatabaseConnection, organization_id: uuid.UUID, *, address: str
    ) -> bool:
        """Copy what reaching the connection's database takes onto a kept record for the removals still waiting
        on it there, and point them at it; the connection may then go or move. Whether there were any.

        The records are locked in id order, as a worker records its claims, and the copy is written only once
        some record names it.
        """
        waiting = (
            select(VectorStoreLeftover.id)
            .where(
                VectorStoreLeftover.connection_id == connection.id,
                VectorStoreLeftover.kept_database_id.is_(None),
                _made_for(connection, address),
            )
            .order_by(VectorStoreLeftover.id)
            .with_for_update()
        )
        kept_id = uuid.uuid4()
        named = await self.db.execute(
            update(VectorStoreLeftover)
            .where(VectorStoreLeftover.id.in_(waiting.scalar_subquery()))
            .values(kept_database_id=kept_id)
            .returning(VectorStoreLeftover.id)
            .execution_options(synchronize_session=False)
        )
        if named.first() is None:
            return False
        self.db.add(
            VectorStoreRemovalDatabase(
                id=kept_id,
                workspace_id=connection.workspace_id,
                organization_id=organization_id,
                connection_id=connection.id,
                provider=connection.provider,
                api_base=connection.api_base,
                encrypted_api_key=connection.encrypted_api_key,
                capabilities=connection.capabilities if connection.last_probe_ok else None,
            )
        )
        await self.db.flush()
        return True

    async def add_on_former_key(
        self,
        *,
        organization_id: uuid.UUID,
        connection_id: uuid.UUID,
        provider: str,
        api_base: str,
        encrypted_api_key: str | None,
        **values: Any,
    ) -> None:
        """A record that reaches the database with a key its connection no longer holds."""
        kept = VectorStoreRemovalDatabase(
            id=uuid.uuid4(),
            workspace_id=values["workspace_id"],
            organization_id=organization_id,
            connection_id=connection_id,
            provider=provider,
            api_base=api_base,
            encrypted_api_key=encrypted_api_key,
        )
        self.db.add(kept)
        await self.add(
            connection_id=connection_id, provider=provider, api_base=api_base, kept_database_id=kept.id, **values
        )

    async def collections_waiting_on(self, connection_id: uuid.UUID) -> list[str]:
        """The collections that removals reaching the database through the connection have not deleted from yet."""
        result = await self.db.execute(
            select(VectorStoreLeftover.collection_names)
            .where(
                VectorStoreLeftover.connection_id == connection_id,
                VectorStoreLeftover.kept_database_id.is_(None),
                VectorStoreLeftover.deleted_once.is_(False),
            )
            .order_by(VectorStoreLeftover.removed_at.desc(), VectorStoreLeftover.id)
        )
        return list(dict.fromkeys(name for names in result.scalars() for name in names))

    async def kept_database(self, kept_id: uuid.UUID) -> VectorStoreRemovalDatabase | None:
        return await self.db.get(VectorStoreRemovalDatabase, kept_id)

    async def erase_unused(self, kept_ids: Collection[uuid.UUID]) -> None:
        """Delete each kept database no record names any more.

        Each is locked before the count, so of two workers finishing its last two records, the later sees the
        other's finish. SQLite has no row locks, so there a write that matches no row takes the engine's one write
        lock first.
        """
        if dialect_name(self.db) != "postgresql":
            await self.db.execute(delete(VectorStoreRemovalDatabase).where(false()))
        for kept_id in sorted(kept_ids):
            locked = await self.db.execute(
                select(VectorStoreRemovalDatabase.id).where(VectorStoreRemovalDatabase.id == kept_id).with_for_update()
            )
            if locked.first() is None:
                continue
            named = select(VectorStoreLeftover.id).where(VectorStoreLeftover.kept_database_id == kept_id).limit(1)
            if (await self.db.execute(named)).first() is None:
                await self.db.execute(
                    delete(VectorStoreRemovalDatabase).where(VectorStoreRemovalDatabase.id == kept_id)
                )

    async def erase_orphaned(self) -> None:
        """Delete every kept copy no record names."""
        named = select(VectorStoreLeftover.id).where(
            VectorStoreLeftover.kept_database_id == VectorStoreRemovalDatabase.id
        )
        await self.db.execute(delete(VectorStoreRemovalDatabase).where(~named.exists()))

    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None:
        """A deleted connection's key kept for its removals goes as the workspace's live keys do, or with its
        organization once the workspace is gone."""
        if not organization_ids and not workspace_ids:
            return
        await self.db.execute(
            update(VectorStoreRemovalDatabase)
            .where(
                or_(
                    VectorStoreRemovalDatabase.organization_id.in_(list(organization_ids)),
                    VectorStoreRemovalDatabase.workspace_id.in_(list(workspace_ids)),
                )
            )
            .values(encrypted_api_key=None)
            .execution_options(synchronize_session=False)
        )

    async def clear_creators(self, user_ids: Collection[str]) -> None:
        await self.db.execute(
            update(VectorStoreLeftover)
            .where(VectorStoreLeftover.created_by.in_(list(user_ids)))
            .values(created_by=None)
            .execution_options(synchronize_session=False)
        )

    async def names_creator(self, user_ids: Collection[str]) -> bool:
        named = VectorStoreLeftover.created_by.in_(list(user_ids))
        return (await self.db.execute(select(VectorStoreLeftover.id).where(named).limit(1))).first() is not None
