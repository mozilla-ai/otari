import re
import uuid
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal, cast

from sqlalchemy import (
    JSON,
    CheckConstraint,
    Connection,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
    event,
    inspect,
)
from sqlalchemy.engine.interfaces import Dialect
from sqlalchemy.orm import InstanceState, Mapped, Mapper, mapped_column
from sqlalchemy.types import TypeDecorator

from gateway.models.base import Base, UtcDateTime
from gateway.models.money import UsdRate, to_usd_or_none
from gateway.types.price_rates import (
    RateColumns,
    columns_from_rates,
    dump_rates,
    load_rates,
    rates_from_columns,
    rates_with_columns,
    readable_rates,
)
from gateway.types.price_unit import PriceUnit, current_unit_name

# Counts an attempt reports in a unit other than tokens, keyed by meter; they are the keys of
# ``billing_meters`` on the row a count settles.
UNIT_METERS: tuple[str, ...] = ("requests", "search_units", "images")

MAX_REPORTED_UNITS = 1_000_000

# ``origin`` is ``config``, ``api``, ``migration``, ``seed`` or (override only) ``operator``;
# ``seed`` is the one origin a later refresh may move.
SEED_ORIGIN = "seed"

# A rate the provider's own listing named; a refresh moves it with the listing, as it moves a seed.
LISTED_ORIGIN = "listed"

# The next start writes it again, so nothing else should replace it.
CONFIG_ORIGIN = "config"

# Set through the API; a refresh never moves it.
API_ORIGIN = "api"

# Set by the operator on an organization override; only such a rate prices a deployment-paid
# request, never a tenant-written one.
OPERATOR_ORIGIN = "operator"

# The rung that answered, in the order ``pricing_service.find_model_pricing`` walks; ``defaults`` is
# not the ``default`` that ``ModelObject.pricing_source`` uses.
PriceSource = Literal["organization", "deployment", "defaults"]

SettledSource = PriceSource | Literal["reported"]
REPORTED_SOURCE: SettledSource = "reported"

HostedPriceSource = Literal["organization", "deployment", "defaults", "provider"]

# Part of each table's key, so a tool's rate and a model's can never be one row. A search or fetch
# instance is keyed by its name alone.
PricingKind = Literal["model", "search", "fetch"]
MODEL_KIND: PricingKind = "model"

_TOOL_PRICE_KEY = re.compile(r"[^:/]+")


def is_tool_price_key(key: str) -> bool:
    return _TOOL_PRICE_KEY.fullmatch(key) is not None


class PricingSnapshot(Base):
    __tablename__ = "pricing_snapshots"

    source: Mapped[str] = mapped_column(primary_key=True)
    snapshot: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class PricingSnapshotHistory(Base):
    """``pricing_snapshots`` is the current state; this is the record, written on every accept and
    never updated.
    """

    __tablename__ = "pricing_snapshot_history"
    __table_args__ = (Index("ix_pricing_snapshot_history_source_accepted_at", "source", "accepted_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    source: Mapped[str] = mapped_column(String(64))
    accepted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    accepted_by: Mapped[str] = mapped_column(String(32))
    model_count: Mapped[int] = mapped_column()
    snapshot: Mapped[str] = mapped_column(Text)


class PriceUnitName(TypeDecorator[str]):
    """Covers a row an older writer adds after the migration that renamed the units, for the one
    release the retired names are read.
    """

    impl = String(16)
    cache_ok = True

    def process_result_value(self, value: str | None, dialect: Dialect) -> str | None:
        return cast(str | None, current_unit_name(value))


class PriceRatesDocument(TypeDecorator[dict[str, Any]]):
    """Not the engine's JSON type, which reads every number as a float, and this column holds money."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: dict[str, Any] | None, dialect: Dialect) -> str | None:
        return None if value is None else dump_rates(value)

    def process_result_value(self, value: str | None, dialect: Dialect) -> dict[str, Any] | None:
        return None if value is None else load_rates(value)


# The columns ``rates`` is the truth of: a write that moves them and not ``rates`` rewrites
# ``rates`` from them, and the reverse.
RATE_COLUMNS = (
    "input_price_per_million",
    "output_price_per_million",
    "cache_read_price_per_million",
    "cache_write_price_per_million",
    "pricing_tiers",
    "unit",
)


class ModelPricing(Base):
    __tablename__ = "model_pricing"

    kind: Mapped[str] = mapped_column(String(16), primary_key=True, default=MODEL_KIND, server_default=MODEL_KIND)
    model_key: Mapped[str] = mapped_column(primary_key=True)
    effective_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        primary_key=True,
        default=lambda: datetime.now(UTC),
    )
    input_price_per_million: Mapped[Decimal] = mapped_column(UsdRate())
    output_price_per_million: Mapped[Decimal] = mapped_column(UsdRate())
    cache_read_price_per_million: Mapped[Decimal | None] = mapped_column(UsdRate(), nullable=True)
    cache_write_price_per_million: Mapped[Decimal | None] = mapped_column(UsdRate(), nullable=True)
    # Each rule applies its rates to the entire request once ``total_input_tokens`` reaches
    # ``min_input_tokens``.
    pricing_tiers: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    # ``token`` for a model, ``request`` for a gateway-run tool, moderation or per-call model,
    # ``image`` for image generation; rate columns are shared.
    unit: Mapped[PriceUnit] = mapped_column(PriceUnitName(), default="token", server_default="token")
    # The models.dev ``cost`` block; the six columns are its text-token view. A writer gives either
    # side and the other is written from it before the flush.
    rates: Mapped[dict[str, Any]] = mapped_column(PriceRatesDocument())
    # ``config`` (the ``pricing:`` block), ``api`` (``POST /v1/pricing``), ``migration``, or
    # ``seed``. NULL on a row written before origins were recorded.
    origin: Mapped[str | None] = mapped_column(String(16), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class OrganizationModelPricing(Base):
    """Resolution is override, then deployment row, then models.dev catalog; overlap is enforced in
    the service because SQLite has no exclusion constraint.
    """

    __tablename__ = "organization_model_pricing"
    __table_args__ = (
        # As a constraint it refuses two rows starting at the same instant; as an index,
        # ``effective_from`` trails so the newest period is index-ordered.
        Index(
            "uq_organization_model_pricing_period_start",
            "organization_id",
            "kind",
            "model_key",
            "effective_from",
            unique=True,
        ),
        # An inverted or zero-width period would resolve for no instant, so it is a storage error.
        CheckConstraint(
            "effective_to IS NULL OR effective_to > effective_from",
            name="ck_organization_model_pricing_period_ordered",
        ),
        # Negative money prices a request as a credit. The service rejects it; these are the
        # backstop, spelled per column so the failure names the rate.
        CheckConstraint(
            "input_price_per_million >= 0",
            name="ck_organization_model_pricing_input_non_negative",
        ),
        CheckConstraint(
            "output_price_per_million >= 0",
            name="ck_organization_model_pricing_output_non_negative",
        ),
        CheckConstraint(
            "cache_read_price_per_million IS NULL OR cache_read_price_per_million >= 0",
            name="ck_organization_model_pricing_cache_read_non_negative",
        ),
        CheckConstraint(
            "cache_write_price_per_million IS NULL OR cache_write_price_per_million >= 0",
            name="ck_organization_model_pricing_cache_write_non_negative",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    # No ``index=True``: the composite lookup index below leads on this column.
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(16), default=MODEL_KIND, server_default=MODEL_KIND)
    model_key: Mapped[str] = mapped_column()
    input_price_per_million: Mapped[Decimal] = mapped_column(UsdRate())
    output_price_per_million: Mapped[Decimal] = mapped_column(UsdRate())
    cache_read_price_per_million: Mapped[Decimal | None] = mapped_column(UsdRate(), nullable=True)
    cache_write_price_per_million: Mapped[Decimal | None] = mapped_column(UsdRate(), nullable=True)
    # Same shape and ``min_input_tokens`` key as ``ModelPricing``, so the transient row an override
    # resolves into needs no tier translation.
    pricing_tiers: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    unit: Mapped[PriceUnit] = mapped_column(PriceUnitName(), default="token", server_default="token")
    rates: Mapped[dict[str, Any]] = mapped_column(PriceRatesDocument())
    origin: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # ``UtcDateTime`` is load-bearing: on SQLite a plain column reads back naive and a browser
    # shifts the period by the reader's UTC offset.
    effective_from: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
    )
    effective_to: Mapped[datetime | None] = mapped_column(UtcDateTime(), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


type PriceRow = ModelPricing | OrganizationModelPricing


def rate_columns(row: PriceRow) -> RateColumns:
    return RateColumns(
        unit=row.unit or "token",
        input_price_per_million=to_usd_or_none(row.input_price_per_million) or Decimal(0),
        output_price_per_million=to_usd_or_none(row.output_price_per_million) or Decimal(0),
        cache_read_price_per_million=to_usd_or_none(row.cache_read_price_per_million),
        cache_write_price_per_million=to_usd_or_none(row.cache_write_price_per_million),
        pricing_tiers=tuple(row.pricing_tiers or ()),
    )


def rates_of(row: PriceRow) -> dict[str, Any]:
    return row.rates if row.rates is not None else rates_from_columns(rate_columns(row))


CACHE_RATE_FIELDS = ("cache_read_price_per_million", "cache_write_price_per_million")

# What each writer keeps of a seeded or listed version too; every other detail needs an operator's.
SET_PRICE_KEEPS = (*CACHE_RATE_FIELDS, "pricing_tiers")
REPRICE_KEEPS = CACHE_RATE_FIELDS


def set_by_operator(origin: str | None) -> bool:
    """A seeded or listed rate is what a dataset or a provider said; nobody chose it."""
    return origin not in (SEED_ORIGIN, LISTED_ORIGIN)


def price_write(
    previous: PriceRow | None,
    *,
    unit: PriceUnit,
    input_price_per_million: Decimal,
    output_price_per_million: Decimal,
    stated: Mapping[str, Any],
    from_any_origin: Collection[str],
) -> tuple[RateColumns, dict[str, Any]]:
    """The columns and block of a price written over ``previous``, the version in force when it takes effect.

    ``stated`` holds the cache rates and ``pricing_tiers`` the writer named, a
    ``None`` clearing one. A detail left unsaid is kept only from a version in
    the same unit: one named in ``from_any_origin`` whoever wrote it, any other
    only where an operator did. A web search price, being per search, is also
    kept from an operator's version in another unit.
    """
    chosen = previous is not None and set_by_operator(previous.origin)
    same_unit = previous is not None and (previous.unit or "token") == unit

    def detail(name: str) -> Any:
        if name in stated:
            return stated[name]
        if previous is None or not same_unit or not (chosen or name in from_any_origin):
            return None
        return getattr(previous, name)

    columns = RateColumns(
        unit=unit,
        input_price_per_million=input_price_per_million,
        output_price_per_million=output_price_per_million,
        cache_read_price_per_million=to_usd_or_none(detail("cache_read_price_per_million")),
        cache_write_price_per_million=to_usd_or_none(detail("cache_write_price_per_million")),
        pricing_tiers=tuple(dict(tier) for tier in detail("pricing_tiers") or ()),
    )
    block = None if previous is None else rates_of(previous)
    return columns, rates_with_columns(block, columns, keep_details=chosen)


def apply_columns(row: PriceRow, columns: RateColumns) -> None:
    row.unit = columns.unit
    row.input_price_per_million = columns.input_price_per_million
    row.output_price_per_million = columns.output_price_per_million
    row.cache_read_price_per_million = columns.cache_read_price_per_million
    row.cache_write_price_per_million = columns.cache_write_price_per_million
    row.pricing_tiers = [dict(tier) for tier in columns.pricing_tiers]


def _before_insert(mapper: Mapper[Any], connection: Connection, row: PriceRow) -> None:
    if row.rates is None:
        row.rates = rates_from_columns(rate_columns(row))
    elif row.input_price_per_million is None and row.output_price_per_million is None:
        apply_columns(row, columns_from_rates(row.rates))


def _before_update(mapper: Mapper[Any], connection: Connection, row: PriceRow) -> None:
    attrs = cast(InstanceState[Any], inspect(row)).attrs
    rates_moved = attrs.rates.history.has_changes()
    columns_moved = any(attrs[name].history.has_changes() for name in RATE_COLUMNS)
    if rates_moved and not columns_moved:
        apply_columns(row, columns_from_rates(readable_rates(row.rates)))
    elif columns_moved and not rates_moved:
        replaced = attrs.origin.history.deleted
        origin = replaced[0] if replaced else row.origin
        row.rates = rates_with_columns(row.rates, rate_columns(row), keep_details=set_by_operator(origin))


for _table in (ModelPricing, OrganizationModelPricing):
    event.listen(_table, "before_insert", _before_insert)
    event.listen(_table, "before_update", _before_update)
