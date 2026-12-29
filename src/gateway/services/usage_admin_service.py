"""Every query is scoped to counts_toward_budget = False and source != gateway, so neither operation
can desync a budget or touch the spend ledger.
"""

import uuid
from collections import defaultdict
from collections.abc import Collection
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import ColumnElement, Select, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.database import describe_database_error
from gateway.core.metered_pricing import BillableUsage, billable_usage, price_billable_usage
from gateway.core.sql import MAX_FILTER_VALUES, match_any, utc_bound
from gateway.log_config import logger
from gateway.models.pricing import ModelPricing
from gateway.models.usage import SERVED_HERE_SLUG, UsageLog
from gateway.repositories.usage_and_telemetry import (
    UsageLogRepository,
    UsageRollupRepository,
    group_hours,
    hour_of,
)
from gateway.schemas.usage_and_telemetry import TOOL_METER_NAMESPACE

# Page selections drive the id path and the UI's largest page is 500; 1000 leaves headroom without
# an unbounded id set.
_MAX_IDS = 1000
# Chunked under SQLite's default 999 bind variables in one IN(), mirroring the ingest path.
_REPRICE_CHUNK = 500

# The bound is on the list itself, since on the str | list[str] union it would also cap one value's
# length and reject long model names.
_CappedValues = Annotated[list[str], Field(max_length=MAX_FILTER_VALUES)]


class UsageSelection(BaseModel):
    """Which imported usage rows an operation targets.

    Exactly one of two modes: a non-empty ``ids`` list (the current UI selection) or
    ``by_filter=True`` with optional filter fields (everything matching). ``by_filter``
    is required for the filter path, so an empty body is a 422 rather than a match of
    every imported row.
    """

    # Dropping an unknown filter would widen what is deleted or repriced.
    model_config = ConfigDict(extra="forbid")

    ids: list[str] | None = Field(default=None, max_length=_MAX_IDS)
    by_filter: bool = False
    source: str | None = None
    # Several values like the read endpoints, since a filter this body cannot express would target
    # more rows than the table showed; same ceiling.
    model: str | _CappedValues | None = None
    user_id: str | _CappedValues | None = None
    api_key_id: str | _CappedValues | None = None
    status: str | None = None
    endpoint: str | None = None
    provider: str | None = None
    # Session attribution, so a bulk op from a session drill-down targets that session, not every
    # imported row in the window.
    source_label: str | None = None
    start_date: datetime | None = None
    end_date: datetime | None = None
    # None: any; True: only rows with a cost; False: only rows with no cost yet.
    priced: bool | None = None
    # Forwarded so every scoping filter is repeatable, though it matches nothing here since only
    # gateway rows carry tool meters.
    tool: str | None = None
    # Matches nothing when true, since imported rows are never deployment-paid; forwarded for the
    # same reason as tool.
    deployment_paid: bool | None = None
    # An operator who filtered to one workspace and chose all N matching must not delete another
    # workspace's rows.
    workspace_id: uuid.UUID | None = None

    @model_validator(mode="after")
    def _require_exactly_one_mode(self) -> "UsageSelection":
        has_ids = bool(self.ids)
        if has_ids == self.by_filter:
            raise ValueError("provide a non-empty `ids` list or set `by_filter` true (exactly one)")
        return self


class UsageDeleteRequest(UsageSelection):
    """Selection of imported usage rows to delete."""

    ...


class UsageDeleteResult(BaseModel):
    """How many imported rows the delete removed."""

    deleted: int = 0


class UsageSetPriceRequest(UsageSelection):
    """Selection of imported usage rows plus the manual per-1M rates to price them at.

    ``input`` and ``output`` are required (every row is charged for them); the cache
    rates are optional and, when omitted, those tokens fold into the fresh-input charge
    exactly as an unpriced cache rate does in normal metered pricing.
    """

    input_price_per_million: float = Field(ge=0)
    output_price_per_million: float = Field(ge=0)
    cache_read_price_per_million: float | None = Field(default=None, ge=0)
    cache_write_price_per_million: float | None = Field(default=None, ge=0)


class UsageSetPriceResult(BaseModel):
    """Outcome of a manual repricing pass.

    ``matched`` imported rows were recomputed; ``updated`` had their stored cost
    changed and ``unchanged`` already matched the recomputed value.
    """

    matched: int = 0
    updated: int = 0
    unchanged: int = 0


def _selection_conditions(
    selection: UsageSelection, *, workspace_ids: Collection[uuid.UUID] | Select[uuid.UUID]
) -> list[ColumnElement[bool]]:
    """source != 'gateway' is the load-bearing guard: budget-exempt gateway rows also have
    counts_toward_budget False and must never be touched.
    """
    conditions: list[ColumnElement[bool]] = [
        UsageLog.source != SERVED_HERE_SLUG,
        UsageLog.counts_toward_budget.is_(False),
        UsageLog.workspace_id.in_(workspace_ids),
    ]
    if selection.ids:
        conditions.append(UsageLog.id.in_(selection.ids))
        return conditions
    if selection.workspace_id is not None:
        conditions.append(UsageLog.workspace_id == selection.workspace_id)
    if selection.source is not None:
        conditions.append(UsageLog.source == selection.source)
    # An empty list is no filter, as in the count endpoint: the N matching an operator confirms must
    # equal what is deleted.
    if selection.model is not None and selection.model != []:
        conditions.append(match_any(UsageLog.model, selection.model))
    if selection.user_id is not None and selection.user_id != []:
        conditions.append(match_any(UsageLog.user_id, selection.user_id))
    if selection.api_key_id is not None and selection.api_key_id != []:
        conditions.append(match_any(UsageLog.api_key_id, selection.api_key_id))
    if selection.status is not None:
        conditions.append(UsageLog.status == selection.status)
    if selection.endpoint is not None:
        conditions.append(UsageLog.endpoint == selection.endpoint)
    if selection.provider is not None:
        conditions.append(UsageLog.provider == selection.provider)
    if selection.source_label is not None:
        conditions.append(UsageLog.source_label == selection.source_label)
    if selection.start_date is not None:
        conditions.append(UsageLog.timestamp >= utc_bound(selection.start_date))
    if selection.end_date is not None:
        conditions.append(UsageLog.timestamp < utc_bound(selection.end_date))
    if selection.priced is True:
        conditions.append(UsageLog.cost.is_not(None))
    elif selection.priced is False:
        conditions.append(UsageLog.cost.is_(None))
    if selection.tool is not None:
        namespace = UsageLog.billing_meters[TOOL_METER_NAMESPACE]
        conditions.append(
            # The text coercion makes a missing key compare as SQL NULL rather than JSON null (see
            # the usage log repository's _tool_used_expr).
            namespace.as_string().is_not(None)
            if selection.tool == "any"
            else namespace[selection.tool]["billed"].as_integer().is_not(None)
        )
    if selection.deployment_paid is not None:
        conditions.append(UsageLog.deployment_paid.is_(selection.deployment_paid))
    return conditions


async def delete_usage(
    db: AsyncSession, request: UsageDeleteRequest, *, workspace_ids: Collection[uuid.UUID] | Select[uuid.UUID]
) -> UsageDeleteResult:
    """Nothing references usage_logs, so a plain bulk delete leaves no orphans."""
    conditions = _selection_conditions(request, workspace_ids=workspace_ids)
    rollup = UsageRollupRepository(db)
    try:
        await rollup.lock()
        deleted_rows = await UsageLogRepository(db).delete_rows(conditions)
        await rollup.rebuild_hours(group_hours(deleted_rows))
        await db.commit()
    except SQLAlchemyError as exc:
        await db.rollback()
        logger.error("usage delete failed: %s", describe_database_error(exc))
        raise
    deleted = len(deleted_rows)
    logger.info("usage delete: removed=%d by_filter=%s", deleted, request.by_filter)
    return UsageDeleteResult(deleted=deleted)


def _row_cache_tokens_included(row: UsageLog) -> bool:
    """A row with neither the column nor meters falls back to the additive shape, the ingest default
    and what every Claude Code import carries.
    """
    if row.cache_tokens_in_prompt is not None:
        return row.cache_tokens_in_prompt
    meters = row.billing_meters or {}
    total_input = meters.get("total_input_tokens")
    if not isinstance(total_input, int):
        return False
    return total_input == (row.prompt_tokens or 0)


def _row_usage(row: UsageLog) -> BillableUsage:
    return billable_usage(
        input_tokens=row.prompt_tokens or 0,
        output_tokens=row.completion_tokens or 0,
        cache_read_tokens=row.cache_read_tokens or 0,
        cache_write_tokens=row.cache_write_tokens or 0,
        cache_write_1h_tokens=row.cache_write_1h_tokens or 0,
        cache_tokens_included=_row_cache_tokens_included(row),
    )


def _manual_pricing(request: UsageSetPriceRequest, row: UsageLog) -> ModelPricing:
    """The key is always qualified so model-keyed rules (Claude 1h cache-write multiple) apply and a
    colon in a model id is not read as a provider.
    """
    return ModelPricing(
        model_key=f"{row.provider or ''}:{row.model}",
        input_price_per_million=request.input_price_per_million,
        output_price_per_million=request.output_price_per_million,
        cache_read_price_per_million=request.cache_read_price_per_million,
        cache_write_price_per_million=request.cache_write_price_per_million,
        pricing_tiers=[],
    )


async def set_usage_price(
    db: AsyncSession, request: UsageSetPriceRequest, *, workspace_ids: Collection[uuid.UUID] | Select[uuid.UUID]
) -> UsageSetPriceResult:
    """Keyset paging forward past last_id is safe while mutating; the pass commits once at the end
    so an error leaves no half-repriced set.
    """
    conditions = _selection_conditions(request, workspace_ids=workspace_ids)
    result = UsageSetPriceResult()
    rollup = UsageRollupRepository(db)

    try:
        await rollup.lock()
        # Gathered from the rows each page actually reprices: a row that arrives
        # between two pages is repriced here, so its hour has to be rebuilt too.
        hours: dict[uuid.UUID, list[int]] = defaultdict(list)
        last_id = ""
        while True:
            rows = (
                (
                    await db.execute(
                        select(UsageLog)
                        .where(*conditions, UsageLog.id > last_id)
                        .order_by(UsageLog.id)
                        .limit(_REPRICE_CHUNK)
                    )
                )
                .scalars()
                .all()
            )
            if not rows:
                break
            for row in rows:
                result.matched += 1
                cost, meters, breakdown = price_billable_usage(_manual_pricing(request, row), _row_usage(row))
                if cost == row.cost:
                    result.unchanged += 1
                    continue
                hours[row.workspace_id].append(hour_of(row.timestamp))
                row.cost = cost
                row.billing_meters = meters
                row.pricing_breakdown = breakdown
                # Cleared, not rewritten: a manual per-1M rate is in no price list, so there is no
                # source to name and NULL is honest.
                row.pricing_source = None
                row.pricing_reference = None
                row.pricing_effective_at = None
                row.pricing_version = None
                row.calculated_at = None
                result.updated += 1
            last_id = rows[-1].id
            # Flush this page's UPDATEs, then detach the objects so the session does not accumulate
            # the whole matched set.
            await db.flush()
            db.expunge_all()
        await rollup.rebuild_hours(hours)
        await db.commit()
    except SQLAlchemyError as exc:
        await db.rollback()
        logger.error("usage set-price failed: %s", describe_database_error(exc))
        raise

    logger.info(
        "usage set-price: matched=%d updated=%d unchanged=%d by_filter=%s",
        result.matched,
        result.updated,
        result.unchanged,
        request.by_filter,
    )
    return result
