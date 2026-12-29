"""A business step is one ``async with uow:`` block; nested blocks join it, and only the outermost commits."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import TracebackType
from typing import Self

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.database import (
    DATABASE_ERRORS,
    create_log_session,
    create_session,
    describe_database_error,
    release_session,
)
from gateway.log_config import logger


class InsideUnitOfWorkError(RuntimeError): ...


class OutsideUnitOfWorkError(RuntimeError): ...


class UnitOfWorkRolledBackError(RuntimeError): ...


class UnitOfWork:
    """Only a service opens a block: repositories flush and never commit, routes never open one; a
    Unit of Work belongs to one task.
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._depth = 0
        self._first_failure: BaseException | None = None

    async def __aenter__(self) -> Self:
        self._depth += 1
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._depth -= 1
        if exc is not None and self._first_failure is None:
            self._first_failure = exc
        if self._depth > 0:
            return

        failure, self._first_failure = self._first_failure, None
        if failure is not None:
            await self._roll_back()
            if exc is None:
                msg = "The step was rolled back because a step inside it failed"
                raise UnitOfWorkRolledBackError(msg) from failure
            return

        try:
            await self._session.commit()
        except BaseException:
            await self._roll_back()
            raise

    @asynccontextmanager
    async def savepoint(self) -> AsyncIterator[Self]:
        self._depth += 1
        outer_failure = self._first_failure
        try:
            async with self._session.begin_nested():
                yield self
        except BaseException:
            # A block inside that failed was undone with the savepoint, so it fails nothing outside it.
            self._first_failure = outer_failure
            raise
        finally:
            self._depth -= 1
        if self._depth == 0:
            try:
                await self._session.commit()
            except BaseException:
                await self._roll_back()
                raise

    async def abandon(self) -> None:
        """A failed statement leaves the session unusable for what runs next; a database error from
        the rollback is logged, never raised.
        """
        if self._depth > 0:
            msg = "A step cannot be abandoned while a block is open"
            raise InsideUnitOfWorkError(msg)
        await self._roll_back()

    async def _roll_back(self) -> None:
        try:
            await self._session.rollback()
        except DATABASE_ERRORS as exc:
            logger.warning("Could not roll back a unit of work: %s", describe_database_error(exc))

    async def release(self) -> bool:
        """Re-read afterward anything read before this; a failed release rolls back, so a caller
        needing durability must check the answer.
        """
        if self._depth > 0:
            msg = "The unit of work's connection cannot be released while a block is open"
            raise InsideUnitOfWorkError(msg)
        return await release_session(self._session)


def session_for(uow: UnitOfWork) -> AsyncSession:
    """Only a repository should call this, so every query stays in the repository layer."""
    if uow._depth == 0:
        msg = "The database session was used outside a unit of work block"
        raise OutsideUnitOfWorkError(msg)
    return uow._session


@asynccontextmanager
async def create_unit_of_work() -> AsyncIterator[UnitOfWork]:
    async with create_session() as session:
        yield UnitOfWork(session)


@asynccontextmanager
async def create_log_unit_of_work() -> AsyncIterator[UnitOfWork]:
    async with create_log_session() as session:
        yield UnitOfWork(session)


@asynccontextmanager
async def create_log_unit_of_work_with_session() -> AsyncIterator[tuple[AsyncSession, UnitOfWork]]:
    """Yield a usage-log job's session beside its Unit of Work, on the metering pool.

    For a metering job that also charges a budget, whose writes still take the session, in the same transaction
    as the rows it records. Both are over the one session, as :func:`create_unit_of_work_with_session` is.
    """
    async with create_log_session() as session:
        yield session, UnitOfWork(session)


@asynccontextmanager
async def create_unit_of_work_with_session() -> AsyncIterator[tuple[AsyncSession, UnitOfWork]]:
    async with create_session() as session:
        yield session, UnitOfWork(session)


__all__ = [
    "InsideUnitOfWorkError",
    "OutsideUnitOfWorkError",
    "UnitOfWork",
    "UnitOfWorkRolledBackError",
    "create_log_unit_of_work",
    "create_log_unit_of_work_with_session",
    "create_unit_of_work",
    "create_unit_of_work_with_session",
    "session_for",
]
