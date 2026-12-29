"""Every write flushes and never commits; the commit boundary stays with the service."""

from collections.abc import Callable
from typing import Any, Generic, TypeVar

from pydantic import BaseModel
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session, SessionTransaction, class_mapper

from gateway.core.unit_of_work import UnitOfWork, session_for

ModelType = TypeVar("ModelType")
CreateSchemaType = TypeVar("CreateSchemaType", bound=BaseModel)
UpdateSchemaType = TypeVar("UpdateSchemaType", bound=BaseModel)


class BaseRepository(Generic[ModelType, CreateSchemaType, UpdateSchemaType]):
    def __init__(self, db: AsyncSession | UnitOfWork, model_class: type[ModelType]):
        self._db = db
        self.model_class = model_class

    @property
    def db(self) -> AsyncSession:
        if isinstance(self._db, UnitOfWork):
            return session_for(self._db)
        return self._db

    async def get(self, entity_id: Any) -> ModelType | None:
        return await self.db.get(self.model_class, entity_id)

    async def get_all(self, *, skip: int = 0, limit: int = 100) -> list[ModelType]:
        """Ordered by primary key because OFFSET/LIMIT over an unordered query can repeat or omit
        rows across pages.
        """
        primary_key = class_mapper(self.model_class).primary_key
        result = await self.db.execute(select(self.model_class).order_by(*primary_key).offset(skip).limit(limit))
        return list(result.scalars().all())

    async def create(self, obj_in: CreateSchemaType) -> ModelType:
        db_obj = self.model_class(**obj_in.model_dump())
        self.db.add(db_obj)
        await self.db.flush()
        await self.db.refresh(db_obj)
        return db_obj

    async def update(self, db_obj: ModelType, obj_in: UpdateSchemaType | dict[str, Any]) -> ModelType:
        """Only fields the caller set are applied, so a partial update cannot reset a column to its
        schema default.
        """
        update_data = obj_in if isinstance(obj_in, dict) else obj_in.model_dump(exclude_unset=True)

        for field, value in update_data.items():
            setattr(db_obj, field, value)

        self.db.add(db_obj)
        await self.db.flush()
        await self.db.refresh(db_obj)
        return db_obj

    async def delete(self, db_obj: ModelType) -> None:
        await self.db.delete(db_obj)
        await self.db.flush()

    async def count(self) -> int:
        result = await self.db.execute(select(func.count()).select_from(self.model_class))
        return result.scalar_one()

    def after_commit(self, callback: Callable[[], None]) -> None:
        """SQLAlchemy fires commit and rollback events for savepoints too, so each is narrowed to
        the outermost transaction the callback was registered in.
        """
        session = self.db.sync_session
        scope = session.get_nested_transaction() or session.get_transaction()
        settled = False

        def committed(committing: Session) -> None:
            nonlocal settled
            if settled or committing.get_nested_transaction() is not None:
                return
            settled = True
            callback()

        def rolled_back(_session: Session, previous: SessionTransaction) -> None:
            nonlocal settled
            transaction = scope
            while transaction is not None:
                if transaction is previous:
                    settled = True
                    return
                transaction = transaction.parent

        event.listen(session, "after_commit", committed)
        event.listen(session, "after_soft_rollback", rolled_back)


__all__ = ["BaseRepository"]
