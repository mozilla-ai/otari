import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, func
from sqlalchemy.engine.interfaces import Dialect
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import TypeDecorator
from sqlmodel import Field, SQLModel

from gateway.types.key_scope import KeyScopeSet


class Base(DeclarativeBase):
    """Shares ``SQLModel.metadata`` so Alembic keeps one ``target_metadata``; separate registries
    keep same-named models (``User``) unambiguous.
    """

    metadata = SQLModel.metadata


class KeyScopeColumn(TypeDecorator[KeyScopeSet]):
    """A name this gateway does not know is left out on the way in, which lets an older worker read
    a row a newer one wrote.
    """

    impl = JSON()
    cache_ok = True

    def process_bind_param(self, value: KeyScopeSet | None, dialect: Dialect) -> list[str] | None:
        return None if value is None else value.stored

    def process_result_value(self, value: list[str] | None, dialect: Dialect) -> KeyScopeSet | None:
        return None if value is None else KeyScopeSet.read(value)


class UtcDateTime(TypeDecorator[datetime]):
    """SQLite ignores ``timezone=True`` and reads back naive datetimes; values are normalized to UTC
    on write and naive reads are stamped UTC.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.utcoffset() is None:
            # Naive datetimes are refused: PostgreSQL interprets them in the session time zone while
            # SQLite stores the wall clock, so the same value would land as different instants.
            msg = "A tenancy timestamp must be timezone-aware; got a naive datetime"
            raise ValueError(msg)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


def _timestamp_field(*, default: Any = None, default_factory: Any = None, column_kwargs: dict[str, Any]) -> Any:
    """Takes ``sa_type`` rather than ``sa_column`` because a ``Column`` declared on a mixin cannot
    attach to more than one table.
    """
    if default_factory is not None:
        return Field(
            default_factory=default_factory,
            sa_type=UtcDateTime(),
            sa_column_kwargs=column_kwargs,
        )
    return Field(
        default=default,
        sa_type=UtcDateTime(),
        sa_column_kwargs=column_kwargs,
    )


class PrimaryKeyMixin(SQLModel):
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)


class CreatedAtMixin(SQLModel):
    created_at: datetime = _timestamp_field(
        default_factory=lambda: datetime.now(UTC),
        column_kwargs={"server_default": func.now()},
    )


class UpdatedAtMixin(SQLModel):
    """``default=None`` is needed: without an explicit default the field is required on the pydantic
    side, which table classes hide but inheriting schemas would not.
    """

    updated_at: datetime | None = _timestamp_field(default=None, column_kwargs={"onupdate": func.now()})
