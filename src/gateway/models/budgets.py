import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import ClassVar, Literal, get_args

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, String, Uuid, false, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from gateway.core.change_audit import AuditScope, ScopeKind
from gateway.models.base import Base, UtcDateTime
from gateway.models.money import UsdCost

# Below the BIGINT ceiling: JSON doubles cannot carry 9223372036854775807, and ``current + reserved
# + held`` near it overflows into a 500; holds are clamped too.
MAX_COUNT_LIMIT = 1_000_000_000_000_000

# About ten years: a longer period overflows now + timedelta(seconds=...) into a 500.
MAX_BUDGET_DURATION_SEC = 10 * 365 * 24 * 3600

# rpm_limit and tpm_limit are 32-bit columns, so a larger value fails on commit rather than validation.
MAX_MINUTE_LIMIT = 2_147_483_647

BUDGET_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"

BUDGET_ORIGIN_CONFIG = "config"

# An enum changes the published OpenAPI schema, so the two published vocabularies stay `Literal`.
ResetAlignment = Literal["calendar_day", "calendar_week", "calendar_month"]
RESET_ALIGNMENTS: tuple[ResetAlignment, ...] = get_args(ResetAlignment)
ALIGN_DAY: ResetAlignment = "calendar_day"
ALIGN_WEEK: ResetAlignment = "calendar_week"
ALIGN_MONTH: ResetAlignment = "calendar_month"

ScopeType = Literal["organization", "workspace", "workspace_member", "org_member", "api_token"]
SCOPE_TYPES: tuple[ScopeType, ...] = get_args(ScopeType)
SCOPE_ORGANIZATION: ScopeType = "organization"
SCOPE_WORKSPACE: ScopeType = "workspace"
SCOPE_WORKSPACE_MEMBER: ScopeType = "workspace_member"
SCOPE_ORG_MEMBER: ScopeType = "org_member"
SCOPE_API_TOKEN: ScopeType = "api_token"

ReservationStatus = Literal["active", "settled", "released", "expired"]
RESERVATION_STATUSES: tuple[ReservationStatus, ...] = get_args(ReservationStatus)
RESERVATION_ACTIVE: ReservationStatus = "active"
RESERVATION_SETTLED: ReservationStatus = "settled"
RESERVATION_RELEASED: ReservationStatus = "released"
RESERVATION_EXPIRED: ReservationStatus = "expired"


class Budget(Base):
    __tablename__ = "budgets"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "name",
        "max_budget",
        "token_limit",
        "request_limit",
        "rpm_limit",
        "tpm_limit",
        "budget_duration_sec",
        "reset_alignment",
    )
    __table_args__ = (
        CheckConstraint(
            "NOT (budget_duration_sec IS NOT NULL AND reset_alignment IS NOT NULL)",
            name="ck_budgets_single_period_source",
        ),
    )

    budget_id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str | None] = mapped_column(default=None)
    # NULL is the deployment's own budget, including every budget the otari-ai cutover migration
    # mints; the organization surface never lists or repoints one.
    organization_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(),
        ForeignKey("organization.id", name="fk_budgets_organization_id", ondelete="CASCADE"),
        default=None,
        index=True,
    )
    # Exact, so the gate ``spend + reserved <= max_budget`` never decides a 403 against an amount an
    # operator did not type.
    max_budget: Mapped[Decimal | None] = mapped_column(UsdCost())
    # A NULL axis is unbounded; there is deliberately no at-least-one-limit constraint because
    # budgets with every limit NULL predate these columns.
    token_limit: Mapped[int | None] = mapped_column(BigInteger(), default=None)
    request_limit: Mapped[int | None] = mapped_column(BigInteger(), default=None)
    # Counted in rate_limit_store rather than in these rows. Read only for a user's own budget, not
    # for a scoped ceiling that names this budget.
    rpm_limit: Mapped[int | None] = mapped_column(default=None)
    tpm_limit: Mapped[int | None] = mapped_column(default=None)
    budget_duration_sec: Mapped[int | None] = mapped_column()
    # Snaps the window to a UTC calendar boundary; 2592000 seconds is not a calendar month.
    reset_alignment: Mapped[str | None] = mapped_column(default=None)
    # ``config`` while config.yml declares this budget. Cleared on the start after the declaration
    # is removed.
    origin: Mapped[str | None] = mapped_column(String(16), default=None)
    # A start writes the config.yml entry back only when its digest differs, so a change made
    # through the API lasts until the entry changes.
    declared_digest: Mapped[str | None] = mapped_column(String(64), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )

    users = relationship("User", back_populates="budget")
    reset_logs = relationship("BudgetResetLog", back_populates="budget")


class BudgetResetLog(Base):
    __tablename__ = "budget_reset_logs"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="SET NULL"), index=True)
    budget_id: Mapped[str] = mapped_column(ForeignKey("budgets.budget_id"), index=True)
    previous_spend: Mapped[Decimal] = mapped_column(UsdCost())
    reset_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    next_reset_at: Mapped[datetime | None] = mapped_column(UtcDateTime())

    user = relationship("User", back_populates="reset_logs")
    budget = relationship("Budget", back_populates="reset_logs")


class ScopedBudget(Base):
    """Each row is an independent ceiling with its own counters and window, so everyone the scope
    names shares one allowance; NULL ``provider_key_id`` caps every provider.
    """

    __tablename__ = "scoped_budgets"
    __audit_scope__: ClassVar[AuditScope] = ("ceiling", "scope_type", "scope_id", "budget_id")
    __audited__: ClassVar[tuple[str, ...]] = ("scope_type", "scope_id", "provider_key_id", "name", "budget_id")
    __table_args__ = (
        # PostgreSQL treats NULLs as distinct in a plain UNIQUE, so aggregate rows (NULL key) need
        # their own partial unique index.
        Index(
            "uq_scoped_budgets_scope_with_key",
            "scope_type",
            "scope_id",
            "provider_key_id",
            unique=True,
            postgresql_where=text("provider_key_id IS NOT NULL"),
            sqlite_where=text("provider_key_id IS NOT NULL"),
        ),
        Index(
            "uq_scoped_budgets_scope_no_key",
            "scope_type",
            "scope_id",
            unique=True,
            postgresql_where=text("provider_key_id IS NULL"),
            sqlite_where=text("provider_key_id IS NULL"),
        ),
        # Non-partial: neither unique index above covers a scan spanning narrowed and aggregate
        # rows.
        Index("ix_scoped_budgets_scope", "scope_type", "scope_id"),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    scope_type: Mapped[str] = mapped_column()
    scope_id: Mapped[str] = mapped_column()
    provider_key_id: Mapped[str | None] = mapped_column(default=None)
    name: Mapped[str | None] = mapped_column(default=None)
    budget_id: Mapped[str] = mapped_column(
        ForeignKey("budgets.budget_id", ondelete="RESTRICT"), nullable=False, index=True
    )
    current_spend: Mapped[Decimal] = mapped_column(UsdCost(), default=Decimal(0), server_default="0")
    # Headroom is ``max_budget - current_spend - reserved_spend``. A period roll zeroes
    # ``current_spend`` only, so a hold taken before the roll is still released correctly.
    reserved_spend: Mapped[Decimal] = mapped_column(UsdCost(), default=Decimal(0), server_default="0")
    # A period roll zeroes ``current_*`` of all three axes and leaves every hold, so a hold taken
    # before a roll is still released correctly.
    current_tokens: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    reserved_tokens: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    current_requests: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    reserved_requests: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    # ``UtcDateTime`` because the gate compares ``period_end`` to an aware ``now``.
    period_start: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    period_end: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class BudgetReservation(Base):
    """The row is written after its holds, so a hold without a row is a bounded leak, never a row
    with no hold.
    """

    __tablename__ = "budget_reservations"
    __table_args__ = (
        Index("ix_budget_reservations_status_expires_at", "status", "expires_at"),
        # Leads on ``user_id`` so one user's reclaim does not pay for the whole deployment's backlog
        # of expired rows; also serves the FK cascade.
        Index("ix_budget_reservations_user_status_expires", "user_id", "status", "expires_at"),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    # No ``index=True``: the composite in ``__table_args__`` leads on this column, and the migration
    # does not create a plain one.
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False)
    estimate: Mapped[Decimal] = mapped_column(UsdCost(), default=Decimal(0), server_default="0")
    # Recorded per axis because a period roll zeroes ``current_*`` and leaves holds, so the sweep
    # must release every axis a leaked hold took.
    token_estimate: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    request_estimate: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    # Distinct from ``estimate > 0``: a zero-cost request on an enforced budget still takes the
    # hold, and the release must match what the reserve did.
    user_reserved: Mapped[bool] = mapped_column(default=False, server_default=false())
    status: Mapped[str] = mapped_column(default=RESERVATION_ACTIVE, server_default=RESERVATION_ACTIVE, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UtcDateTime(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class BudgetReservationScope(Base):
    """``scoped_budget_id`` is not a foreign key: a ceiling deleted while a request is in flight
    leaves an orphan line that the release skips.
    """

    __tablename__ = "budget_reservation_scopes"
    __table_args__ = (Index("ix_budget_reservation_scopes_reservation_id", "reservation_id"),)

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    reservation_id: Mapped[str] = mapped_column(
        ForeignKey("budget_reservations.id", ondelete="CASCADE"), nullable=False
    )
    scoped_budget_id: Mapped[str] = mapped_column(nullable=False)
    amount: Mapped[Decimal] = mapped_column(UsdCost(), default=Decimal(0), server_default="0")
    token_amount: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")
    request_amount: Mapped[int] = mapped_column(BigInteger(), default=0, server_default="0")


class WorkspaceBudgetDefault(Base):
    """A template with no counters; each member gets a ``ScopedBudget`` made from it, and a member's
    own ceiling for the same ``provider_key_id`` wins.
    """

    __tablename__ = "workspace_budget_defaults"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("provider_key_id", "budget_id")
    __table_args__ = (
        # NULLs are distinct in a plain UNIQUE on PostgreSQL and SQLite, so aggregate (NULL-key)
        # rows need their own partial index.
        Index(
            "uq_workspace_budget_defaults_with_key",
            "workspace_id",
            "provider_key_id",
            unique=True,
            postgresql_where=text("provider_key_id IS NOT NULL"),
            sqlite_where=text("provider_key_id IS NOT NULL"),
        ),
        Index(
            "uq_workspace_budget_defaults_no_key",
            "workspace_id",
            unique=True,
            postgresql_where=text("provider_key_id IS NULL"),
            sqlite_where=text("provider_key_id IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), nullable=False, index=True
    )
    provider_key_id: Mapped[str | None] = mapped_column(default=None)
    # RESTRICT: deleting a budget a workspace hands out is refused rather than silently withdrawing
    # the limit from every ceiling it materialized.
    budget_id: Mapped[str] = mapped_column(
        ForeignKey("budgets.budget_id", ondelete="RESTRICT"), nullable=False, index=True
    )
    # On SQLite a plain ``DateTime(timezone=True)`` round-trips naive, so the ``.isoformat()`` wire
    # value would carry no offset and a browser would read it as local time.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
