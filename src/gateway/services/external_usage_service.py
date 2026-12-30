"""Imported rows are always ``counts_toward_budget=False`` and idempotent on ``(source,
source_event_id)``; the schema rejects prompts and completions.
"""

import functools
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, NamedTuple

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.config import API_ROOT
from gateway.core.metered_pricing import (
    BillableUsage,
    ChargeLine,
    billable_usage,
    effective_rates,
    price_billable_usage,
    priced_per_request,
)
from gateway.core.sql import INGEST_LOCK_TIMEOUT_MS, insert_ignoring_duplicates, utc_bound
from gateway.log_config import logger
from gateway.models.api_keys import APIKey
from gateway.models.pricing import MODEL_KIND, ModelPricing
from gateway.models.usage import SERVED_HERE_SLUG, UsageLog
from gateway.models.users import User
from gateway.repositories.usage_and_telemetry import UsageRollupRepository
from gateway.services.pricing import AppliedRate, PriceFacts, apply_rules
from gateway.services.pricing_service import (
    OverridePeriod,
    default_model_pricing,
    default_pricing_enabled,
    load_organization_override_index,
    normalize_effective_at,
    resolve_organization_override,
)
from gateway.services.workspace_scope import organization_for_workspace_id, resolve_workspace_id

# The IN() list is chunked to stay under SQLite's default variable limit (999).
from otari_agent.usage_import import MAX_EVENTS_PER_BATCH as MAX_EVENTS_PER_BATCH

_MAX_ERRORS = 100
_IN_CHUNK = 500
_SLUG_PATTERN = r"^[a-zA-Z0-9._:-]+$"
# Deliberately narrow, token-like values only, so an importer cannot smuggle prompt or response
# prose into these fields.
_IDENT_PATTERN = r"^[A-Za-z0-9._:/\-]+$"
# Vertex and Bedrock model ids carry ``@``; only the model field allows it, so a span naming one is
# booked rather than dropped.
_MODEL_PATTERN = r"^[A-Za-z0-9._:/\-@]+$"
# Capped at the usage_logs 32-bit integer width so absurd counts are a 422, not a database error
# that fails the whole batch.
_MAX_TOKENS = 2_147_483_647


def is_reserved_source(value: str) -> bool:
    """An import under a reserved slug would masquerade as native traffic: the batch schema 422s it
    and the OTLP route falls back to its default source.
    """
    return value.lower() == SERVED_HERE_SLUG


class ExternalUsageEvent(BaseModel):
    """One imported usage event. Content-free: token counts and metadata only.

    ``extra="forbid"`` rejects any unexpected field (e.g. a stray ``prompt`` or
    ``completion``) with a 422 rather than silently dropping it, so no prompt or
    completion text can ever be accepted here.
    """

    model_config = ConfigDict(extra="forbid")

    source_event_id: str = Field(min_length=1, max_length=256, pattern=_IDENT_PATTERN)
    timestamp: datetime
    provider: str = Field(min_length=1, max_length=128, pattern=_IDENT_PATTERN)
    model: str = Field(min_length=1, max_length=256, pattern=_MODEL_PATTERN)
    status: str = Field(default="success", pattern=r"^(success|error)$")
    input_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    output_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    cache_read_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    cache_write_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    cache_write_1h_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    reasoning_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    # The OpenAI shape includes cached tokens in ``input_tokens``; the default Anthropic shape is
    # additive, and cost reads this to avoid double-counting.
    cache_tokens_in_prompt: bool = Field(default=False)
    duration_ms: int | None = Field(default=None, ge=0, le=_MAX_TOKENS)
    session_label: str | None = Field(default=None, max_length=256, pattern=_IDENT_PATTERN)
    user_id: str | None = Field(default=None, max_length=256)

    @field_validator("timestamp")
    @classmethod
    def _in_utc(cls, value: datetime) -> datetime:
        return utc_bound(value)

    @model_validator(mode="after")
    def _total_fits_its_column(self) -> "ExternalUsageEvent":
        if self.input_tokens + self.output_tokens > _MAX_TOKENS:
            raise ValueError(f"input_tokens and output_tokens together must be at most {_MAX_TOKENS}")
        return self


class ExternalEventsRequest(BaseModel):
    """A batch of imported usage events sharing a source and default user.

    ``extra="forbid"`` here mirrors the per-event schema: a stray content field at
    the batch level (e.g. a top-level ``prompt``) is a 422, not silently ignored.
    """

    model_config = ConfigDict(extra="forbid")

    source: str = Field(pattern=_SLUG_PATTERN, max_length=64)
    # When the caller authenticates with an API key, usage binds to that key's user; the master key
    # must supply a user.
    user_id: str | None = Field(default=None, min_length=1, max_length=256)
    events: list[ExternalUsageEvent] = Field(min_length=1, max_length=MAX_EVENTS_PER_BATCH)

    @field_validator("source")
    @classmethod
    def _not_reserved(cls, value: str) -> str:
        if is_reserved_source(value):
            raise ValueError(
                f"source '{SERVED_HERE_SLUG}' is reserved for usage Otari served itself; pick another slug."
            )
        return value


# These spans repeat usage on several levels of one request's span tree, so they get their own
# mapping instead of the generic GenAI one.
CLAUDE_SCOPE_PREFIX = "com.anthropic."
CLAUDE_SOURCE = "claude_platform"
_CLAUDE_SDK_SCOPE_PREFIX = "com.anthropic.sdk."
_CLAUDE_PROVIDERS = {"aws.bedrock": "bedrock", "gcp.vertex_ai": "vertexaianthropic"}


def token_count(value: Any) -> int:
    try:
        return max(int(value), 0)
    except (TypeError, ValueError):
        return 0


def _claude_event(
    attrs: Mapping[str, Any],
    *,
    event_id: str,
    model: Any,
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
    cache_write_1h: int = 0,
    reasoning: int = 0,
    timestamp: datetime | None,
    duration_ms: float | None,
    failed: bool,
) -> ExternalUsageEvent | None:
    provider = str(attrs.get("gen_ai.provider.name") or "anthropic")
    session = attrs.get("anthropic.session.id") or attrs.get("gen_ai.conversation.id")
    # A caller names its own conversation id, so one that is not identifier-shaped
    # loses the label rather than the usage.
    label = str(session) if session else None
    if label and (len(label) > 256 or not re.fullmatch(_IDENT_PATTERN, label)):
        label = None
    if not (model and timestamp and (input_tokens or output_tokens)):
        return None
    try:
        return ExternalUsageEvent(
            source_event_id=event_id,
            timestamp=timestamp,
            provider=_CLAUDE_PROVIDERS.get(provider, provider),
            model=str(model),
            status="error" if failed else "success",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            cache_write_1h_tokens=cache_write_1h,
            reasoning_tokens=reasoning,
            # ``gen_ai.usage.input_tokens`` counts the cache reads and writes here, unlike Claude
            # Code's additive counts.
            cache_tokens_in_prompt=True,
            duration_ms=int(duration_ms) if duration_ms is not None else None,
            session_label=label,
        )
    except ValidationError:
        return None


def claude_usage_events(
    name: str,
    attrs: Mapping[str, Any],
    *,
    scope: str,
    span_key: str,
    timestamp: datetime | None,
    duration_ms: float | None,
    failed: bool,
) -> list[ExternalUsageEvent]:
    """Each token is booked from one level only, since a request's usage repeats on its create,
    model_request and compaction spans.
    """
    events: list[ExternalUsageEvent | None] = []
    if name == "anthropic.messages.create":
        response_id = attrs.get("gen_ai.response.id")
        if not response_id:
            return []
        model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
        # A streamed SDK span splits out only cache writes made before the first output token, so
        # its 1h share is left unknown.
        partial_split = scope.startswith(_CLAUDE_SDK_SCOPE_PREFIX) and attrs.get("gen_ai.request.stream") is True
        events.append(
            _claude_event(
                attrs,
                event_id=str(response_id),
                input_tokens=token_count(attrs.get("gen_ai.usage.input_tokens")),
                output_tokens=token_count(attrs.get("gen_ai.usage.output_tokens")),
                cache_read=token_count(attrs.get("gen_ai.usage.cache_read.input_tokens")),
                cache_write=token_count(attrs.get("gen_ai.usage.cache_write.input_tokens")),
                cache_write_1h=0
                if partial_split
                else token_count(attrs.get("anthropic.usage.cache_creation.ephemeral_1h_input_tokens")),
                reasoning=token_count(attrs.get("gen_ai.usage.reasoning.output_tokens")),
                model=model,
                timestamp=timestamp,
                duration_ms=duration_ms,
                failed=failed,
            )
        )
        # Compaction tokens are outside ``gen_ai.usage.*`` and carry no cache breakdown, so their
        # cached share bills at the input rate.
        events.append(
            _claude_event(
                attrs,
                event_id=f"{response_id}:compaction",
                input_tokens=token_count(attrs.get("anthropic.usage.compaction.input_tokens")),
                output_tokens=token_count(attrs.get("anthropic.usage.compaction.output_tokens")),
                model=model,
                timestamp=timestamp,
                duration_ms=None,
                failed=failed,
            )
        )
    elif name == "anthropic.model_request" and attrs.get("anthropic.session.id"):
        events.append(
            _claude_event(
                attrs,
                event_id=span_key,
                model=attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model"),
                input_tokens=token_count(attrs.get("gen_ai.usage.input_tokens")),
                output_tokens=token_count(attrs.get("gen_ai.usage.output_tokens")),
                cache_read=token_count(attrs.get("gen_ai.usage.cache_read.input_tokens")),
                cache_write=token_count(attrs.get("gen_ai.usage.cache_write.input_tokens")),
                timestamp=timestamp,
                duration_ms=duration_ms,
                failed=failed,
            )
        )
    return [event for event in events if event is not None]


class ReadUsage(NamedTuple):
    source: str
    event: ExternalUsageEvent
    span_key: tuple[str, str]
    # True when the id is the response's own, which another span of the same call can also carry.
    names_response: bool = True


def one_booking_per_response(
    read: list[ReadUsage],
) -> tuple[list[tuple[str, ExternalUsageEvent]], dict[tuple[str, str], tuple[str, str]]]:
    """A Claude SDK or API span's booking wins over any other; among the rest the one reporting the
    most tokens wins.
    """

    def tokens(event: ExternalUsageEvent) -> int:
        cache = 0 if event.cache_tokens_in_prompt else event.cache_read_tokens + event.cache_write_tokens
        return event.input_tokens + event.output_tokens + cache

    def rank(usage: ReadUsage) -> tuple[int, int]:
        claude = usage.source == CLAUDE_SOURCE
        return (usage.event.cache_write_1h_tokens if claude else 0, tokens(usage.event))

    claude = {usage.event.source_event_id for usage in read if usage.source == CLAUDE_SOURCE}
    best: dict[tuple[bool, str], int] = {}
    first: dict[tuple[bool, str], tuple[str, str]] = {}
    for index, usage in enumerate(read):
        event_id = usage.event.source_event_id
        from_claude = usage.source == CLAUDE_SOURCE
        if not usage.names_response or (not from_claude and event_id in claude):
            continue
        group = (from_claude, event_id)
        first.setdefault(group, usage.span_key)
        kept = best.get(group)
        if kept is None or rank(usage) > rank(read[kept]):
            best[group] = index
    pairs: list[tuple[str, ExternalUsageEvent]] = []
    event_spans: dict[tuple[str, str], tuple[str, str]] = {}
    for index, usage in enumerate(read):
        group = (usage.source == CLAUDE_SOURCE, usage.event.source_event_id)
        if not usage.names_response:
            span_key = usage.span_key
        elif best.get(group) == index:
            span_key = first[group] if group[0] else usage.span_key
        else:
            continue
        pairs.append((usage.source, usage.event))
        event_spans.setdefault((usage.source, usage.event.source_event_id), span_key)
    return pairs, event_spans


@dataclass(frozen=True)
class PricedEvent:
    source_event_id: str
    session_label: str | None
    timestamp: datetime
    cost: Decimal
    source: str
    # USD per million tokens, a threshold tier applied; a cache meter with no rate of its own bills
    # at the input rate.
    rates: Mapping[str, Decimal]


def _priced_at(pricing: ModelPricing, usage: BillableUsage, at: datetime) -> AppliedRate:
    """An event does not say whether it carried a video, ran over a websocket or in a batch, so a
    rule on any of them is skipped.
    """
    facts = PriceFacts(context=usage.total_input_tokens, at=at, input_video=None, websocket=None, batch=None)
    return apply_rules(pricing, facts)


def _rates(pricing: ModelPricing, usage: BillableUsage, at: datetime) -> dict[str, Decimal]:
    if priced_per_request(pricing):
        return {}
    try:
        rates = effective_rates(_priced_at(pricing, usage, at).rate, usage.total_input_tokens)
    except ValueError:
        return {}
    return rates.token_rates(usage)


class ExternalIngestError(BaseModel):
    """A single rejected event, with enough context to fix it and retry."""

    index: int
    source_event_id: str | None
    detail: str


class ExternalIngestResult(BaseModel):
    """Per-batch outcome. Re-submitting is safe: prior events count as duplicates."""

    accepted: int = 0
    duplicate: int = 0
    rejected: int = 0
    errors: list[ExternalIngestError] = Field(default_factory=list)


def _resolve_target_user(
    event_user: str | None,
    batch_user: str | None,
    key_user: str | None,
    *,
    is_master: bool,
    reject_mismatch: bool,
) -> tuple[str | None, str | None]:
    """A key can never attribute cost to someone else: naming a different user through an API key is
    rejected (strict) or ignored (lenient).
    """
    requested = event_user or batch_user
    if is_master:
        if requested is None:
            return None, "user_id is required for master-key ingestion (set the batch user_id or a per-event user_id)."
        return requested, None
    if key_user is None:
        return None, "This API key has no associated user to attribute usage to."
    if requested is not None and requested != key_user and reject_mismatch:
        return None, (
            f"user_id '{requested}' does not match this API key's user '{key_user}'. "
            "Omit user_id to attribute to the key's user, or use the master key to import for other users."
        )
    return key_user, None


def _reject(result: ExternalIngestResult, index: int, source_event_id: str | None, detail: str) -> None:
    result.rejected += 1
    if len(result.errors) < _MAX_ERRORS:
        result.errors.append(ExternalIngestError(index=index, source_event_id=source_event_id, detail=detail))


def _model_keys(provider: str, model: str) -> list[str]:
    return [f"{provider}:{model}", f"{provider}/{model}"]


class BatchPricing(NamedTuple):
    """``model_pricing`` is a version series per key and ``organization_model_pricing`` a set of
    periods; each event has its own timestamp.
    """

    deployment: dict[str, list[tuple[datetime, ModelPricing]]]
    overrides: dict[str, list[OverridePeriod]]


async def _load_pricing_index(
    db: AsyncSession, pairs: set[tuple[str, str]], organization_id: uuid.UUID | None
) -> BatchPricing:
    """A per-event ``find_model_pricing`` would be an N+1 since each event has its own timestamp, so
    the full history is pulled in a few queries.
    """
    keys: set[str] = set()
    for provider, model in pairs:
        keys.update(_model_keys(provider, model))
    index: dict[str, list[tuple[datetime, ModelPricing]]] = {}
    for start in range(0, len(keys), _IN_CHUNK):
        chunk = list(keys)[start : start + _IN_CHUNK]
        if not chunk:
            continue
        rows = (
            (
                await db.execute(
                    select(ModelPricing).where(ModelPricing.kind == MODEL_KIND, ModelPricing.model_key.in_(chunk))
                )
            )
            .scalars()
            .all()
        )
        for row in rows:
            index.setdefault(row.model_key, []).append((normalize_effective_at(row.effective_at), row))
    for entries in index.values():
        entries.sort(key=lambda pair: pair[0])
    overrides: dict[str, list[OverridePeriod]] = {}
    if organization_id is not None:
        overrides = await load_organization_override_index(db, organization_id, keys)
    return BatchPricing(deployment=index, overrides=overrides)


def _resolve_pricing(
    index: BatchPricing,
    provider: str,
    model: str,
    timestamp: datetime,
) -> ModelPricing | None:
    """The timestamp is the event's own, so imported usage prices at the rate in force then, and a
    row's cost is settled once at ingest.
    """
    lookup = normalize_effective_at(timestamp)
    override = resolve_organization_override(index.overrides, _model_keys(provider, model), lookup)
    if override is not None:
        return override
    for key in _model_keys(provider, model):
        match: ModelPricing | None = None
        for effective_at, row in index.deployment.get(key, ()):
            if effective_at <= lookup:
                match = row
            else:
                break
        if match is not None:
            return match
    if default_pricing_enabled():
        return default_model_pricing(provider, model, lookup)
    return None


def _build_usage(event: ExternalUsageEvent) -> BillableUsage:
    return billable_usage(
        input_tokens=event.input_tokens,
        output_tokens=event.output_tokens,
        cache_read_tokens=event.cache_read_tokens,
        cache_write_tokens=event.cache_write_tokens,
        cache_write_1h_tokens=event.cache_write_1h_tokens,
        cache_tokens_included=event.cache_tokens_in_prompt,
    )


def _build_row(
    source: str,
    user_id: str,
    event: ExternalUsageEvent,
    pricing: ModelPricing | None,
    api_key_id: str | None,
    workspace_id: uuid.UUID,
) -> UsageLog:
    cost: Decimal | None = None
    meters: dict[str, int] | None = None
    breakdown: list[ChargeLine] | None = None
    if pricing is not None:
        usage = _build_usage(event)
        applied = _priced_at(pricing, usage, event.timestamp)
        cost, meters, lines = price_billable_usage(applied.rate, usage)
        breakdown = applied.explain(lines)
    return UsageLog(
        workspace_id=workspace_id,
        api_key_id=api_key_id,
        user_id=user_id,
        timestamp=event.timestamp,
        model=event.model,
        provider=event.provider,
        endpoint="external",
        source=source,
        source_event_id=event.source_event_id,
        source_label=event.session_label,
        counts_toward_budget=False,
        prompt_tokens=event.input_tokens,
        completion_tokens=event.output_tokens,
        total_tokens=event.input_tokens + event.output_tokens,
        cache_read_tokens=event.cache_read_tokens,
        cache_write_tokens=event.cache_write_tokens,
        cache_write_1h_tokens=event.cache_write_1h_tokens,
        reasoning_tokens=event.reasoning_tokens,
        # Persisted so a row repriced later (``POST /v1/usage/set-price``) is priced the way it was
        # reported, not the way its numbers look.
        cache_tokens_in_prompt=event.cache_tokens_in_prompt,
        billing_meters=meters,
        pricing_breakdown=breakdown,
        cost=cost,
        status=event.status,
        latency_ms=event.duration_ms,
    )


async def _insert_rows(
    db: AsyncSession,
    source: str,
    rows: list[tuple[int, UsageLog]],
    result: ExternalIngestResult,
) -> None:
    """A refusal other than a duplicate (an API key deleted mid-import) fails the statement, so the
    batch falls back to row-at-a-time inserts.
    """
    if not rows:
        return
    insert = functools.partial(
        insert_ignoring_duplicates,
        conflict=(UsageLog.source, UsageLog.source_event_id),
        returning=UsageLog.id,
        lock_timeout_ms=INGEST_LOCK_TIMEOUT_MS,
    )
    # A bulk insert is no ORM flush, so the rows it wrote are added to their hours here.
    rollup = UsageRollupRepository(db)
    try:
        inserted = await insert(db, [row for _, row in rows])
        await rollup.add_rows(inserted)
        await db.commit()
    except IntegrityError:
        await db.rollback()
    else:
        result.accepted += len(inserted)
        result.duplicate += len(rows) - len(inserted)
        return

    refused = 0
    for index, row in rows:
        try:
            inserted = await insert(db, [row])
            await rollup.add_rows(inserted)
            await db.commit()
        except IntegrityError:
            await db.rollback()
            refused += 1
            _reject(result, index, row.source_event_id, "The database refused this event.")
        else:
            result.accepted += len(inserted)
            result.duplicate += 1 - len(inserted)
    if refused:
        logger.warning("external usage: %d events refused by the database for source=%s", refused, source)


async def ingest_external_events(
    db: AsyncSession,
    request: ExternalEventsRequest,
    *,
    api_key: APIKey | None,
    is_master_key: bool,
    reject_user_mismatch: bool,
    priced: list[PricedEvent] | None = None,
) -> ExternalIngestResult:
    """An API key used for import must be budget-exempt, since imported usage cannot be blocked
    before it happens; the master key imports as observability.
    """
    if api_key is not None and not api_key.exclude_from_budget:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "External usage can only be imported with a budget-exempt API key (or the master key). "
                "Imported usage is retrospective and cannot be budget-enforced, so it must not count toward "
                f"a budget. Set exclude_from_budget on this key (Keys page toggle, or PATCH {API_ROOT}/keys/{{id}}), "
                "or import with a key that already has it."
            ),
        )
    result = ExternalIngestResult()
    # A key's ``reject_user_mismatch`` overrides the deployment setting here as on the request path;
    # usage binds to the key's own user.
    key_override = api_key.reject_user_mismatch if api_key is not None else None
    reject_mismatch = reject_user_mismatch if key_override is None else key_override
    key_user = str(api_key.user_id) if api_key and api_key.user_id else None
    api_key_id = api_key.id if api_key else None
    seen_in_batch: set[str] = set()
    # A batch imported under the master key is a deployment-wide write and lands in the default
    # workspace.
    usage_workspace_id = await resolve_workspace_id(db, api_key)

    rows: list[tuple[int, UsageLog]] = []

    candidate_users = sorted(u for u in ({request.user_id, key_user} | {e.user_id for e in request.events}) if u)
    active_users: set[str] = set()
    # Chunked because a full batch with per-event user_ids can exceed SQLite's bind-variable limit.
    for start in range(0, len(candidate_users), _IN_CHUNK):
        chunk = candidate_users[start : start + _IN_CHUNK]
        active_users.update(
            (await db.execute(select(User.user_id).where(User.user_id.in_(chunk), User.deleted_at.is_(None))))
            .scalars()
            .all()
        )
    # The organization comes from the key's workspace, never the request: taking it from the
    # importer would let an import use another organization's rates.
    pricing_organization_id = await organization_for_workspace_id(db, usage_workspace_id)
    pricing_index = await _load_pricing_index(
        db, {(e.provider, e.model) for e in request.events}, pricing_organization_id
    )

    for index, event in enumerate(request.events):
        target_user, bind_error = _resolve_target_user(
            event.user_id,
            request.user_id,
            key_user,
            is_master=is_master_key,
            reject_mismatch=reject_mismatch,
        )
        if bind_error is not None or target_user is None:
            _reject(result, index, event.source_event_id, bind_error or "Could not attribute usage to a user.")
            continue
        if target_user not in active_users:
            _reject(
                result,
                index,
                event.source_event_id,
                f"user_id '{target_user}' not found. Create the user via POST {API_ROOT}/users first.",
            )
            continue

        if event.source_event_id in seen_in_batch:
            result.duplicate += 1
            continue
        seen_in_batch.add(event.source_event_id)

        # Imported usage is budget-exempt, so ``require_pricing`` does not apply; a model with no
        # price records ``cost=null`` and the row still lands.
        pricing = _resolve_pricing(pricing_index, event.provider, event.model, event.timestamp)
        row = _build_row(request.source, target_user, event, pricing, api_key_id, usage_workspace_id)
        rows.append((index, row))
        if priced is not None and row.cost is not None:
            priced.append(
                PricedEvent(
                    event.source_event_id,
                    event.session_label,
                    event.timestamp,
                    row.cost,
                    request.source,
                    _rates(pricing, _build_usage(event), event.timestamp) if pricing is not None else {},
                )
            )

    await _insert_rows(db, request.source, rows, result)

    logger.info(
        "external usage ingest: source=%s accepted=%d duplicate=%d rejected=%d",
        request.source,
        result.accepted,
        result.duplicate,
        result.rejected,
    )
    return result
