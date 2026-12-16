"""Gotcha: another model class named ``User`` is the dashboard sign-in identity."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import JSON, BigInteger, DateTime, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column, relationship

from gateway.models.base import Base, UtcDateTime
from gateway.models.money import UsdCost


class User(Base):
    __tablename__ = "users"
    # One row per end user a service names. NULLs are distinct, so every user that
    # is not an end user stays out of it.
    __table_args__ = (Index("uq_users_parent_external_id", "parent_user_id", "external_id", unique=True),)

    user_id: Mapped[str] = mapped_column(primary_key=True)
    alias: Mapped[str | None] = mapped_column()
    # Exact to the micro-dollar like the ``usage_logs`` rows that sum into it; a float drifted (four
    # completions left 0.6619999999999999) until the budget reset.
    spend: Mapped[Decimal] = mapped_column(UsdCost(), default=Decimal(0))
    # The committed amount is ``spend + reserved``, where ``reserved`` holds requests that have not settled.
    reserved: Mapped[Decimal] = mapped_column(UsdCost(), default=Decimal(0), server_default="0")
    # Gated by the same budget's ``token_limit`` and ``request_limit`` as the USD pair is by
    # ``max_budget``; named separately because bare ``spend``/``reserved`` are USD.
    current_tokens: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    reserved_tokens: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    current_requests: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    reserved_requests: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    # Indexed: the budgets list groups users by this column, so an unindexed FK turns that page into
    # a users table scan.
    budget_id: Mapped[str | None] = mapped_column(ForeignKey("budgets.budget_id"), index=True)
    # Default access list inherited by keys without one: null is unrestricted, [] denies all; a key
    # may narrow but never broaden it.
    allowed_models: Mapped[list[str] | None] = mapped_column(JSON)
    # Default search tool allow-list the user's keys inherit, in the key's grammar; a key may narrow
    # it but never broaden it.
    allowed_tools: Mapped[list[str] | None] = mapped_column(JSON)
    # ``UtcDateTime`` because the budget gate compares these to an aware ``now`` and a plain
    # ``DateTime(timezone=True)`` reads back naive on SQLite.
    budget_started_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    next_budget_reset_at: Mapped[datetime | None] = mapped_column(UtcDateTime())
    blocked: Mapped[bool] = mapped_column(default=False)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSON, default=dict)
    # Set on an end user a service key created for a caller-named id; ``user_id`` is generated, so
    # two services naming one end user get two rows.
    parent_user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    external_id: Mapped[str | None] = mapped_column()

    budget = relationship("Budget", back_populates="users")
    api_keys = relationship("APIKey", back_populates="user", passive_deletes=True)
    usage_logs = relationship("UsageLog", back_populates="user", passive_deletes=True)
    reset_logs = relationship("BudgetResetLog", back_populates="user", passive_deletes=True)
