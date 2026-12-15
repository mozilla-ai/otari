"""Ingest externally-observed usage events into the usage log.

Subscription-backed agents (e.g. Claude Code) never route through the gateway, so
their usage is invisible to Otari. This service accepts normalized, content-free
usage events, prices them at the rate effective for the event's own timestamp
(the importing workspace's organization override where it has one, otherwise the
deployment price list), and records them as ``usage_logs`` rows with a ``source``
provenance tag. Imported rows are attributed to a user and carry their real
(API-equivalent) cost, but are always ``counts_toward_budget=False``:
retrospective usage cannot be reserved, so it is recorded and shown in cost
analytics without ever gating or mutating ``users.spend``.

Idempotency: rows are keyed by ``(source, source_event_id)`` (a unique constraint).
Re-submitting a batch counts already-present events as duplicates and never creates
a second row. The endpoint accepts only metadata and numeric token counts; prompts,
completions, and tool payloads are rejected by the request schema, not stored.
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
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
from gateway.core.sql import INGEST_LOCK_TIMEOUT_MS, insert_ignoring_duplicates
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

# Bounds. The batch cap is owned by the CLI's distribution (see
# otari_agent.usage_import) and re-exported here for the OTLP route; the error
# list is capped so one bad batch can't return an unbounded payload; the IN()
# list is chunked to stay under SQLite's default variable limit (999).
from otari_agent.usage_import import MAX_EVENTS_PER_BATCH as MAX_EVENTS_PER_BATCH

_MAX_ERRORS = 100
_IN_CHUNK = 500
# Slug pattern for a source: keep provenance identifiers boring so they are safe to
# render and group on.
_SLUG_PATTERN = r"^[a-zA-Z0-9._:-]+$"
# Identifier grammar for the other stored metadata (event id, provider, model,
# session label). Deliberately narrow: token-like values only, so an importer
# cannot smuggle prompt/response prose into these fields despite the content-free
# contract. Allows the punctuation real ids and model names use (`msg_...`,
# `openai/gpt-4o`, `project:otari`, git branches) but rejects free text.
_IDENT_PATTERN = r"^[A-Za-z0-9._:/\-]+$"
# Model ids also carry the `@` Vertex and Bedrock publish (`claude-sonnet-4-5@20250929`,
# `claude-haiku-5-5@default`). Only the model field takes it: a span naming one of
# those is booked rather than dropped, and the other identifiers keep the grammar.
_MODEL_PATTERN = r"^[A-Za-z0-9._:/\-@]+$"
# Cap numeric fields at the usage_logs 32-bit integer column width so absurd
# counts are a 422, not a database error that fails the whole batch.
_MAX_TOKENS = 2_147_483_647


def is_reserved_source(value: str) -> bool:
    """Whether ``value`` claims to be usage Otari served itself, in any case.

    An import under that slug would masquerade as native traffic. Both ingest doors
    read this: the batch schema below turns it into a 422, and the OTLP route falls
    back to its default source rather than 422-ing an exporter.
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
    # Token counts are capped at the usage_logs column width (32-bit signed int);
    # anything larger would fail the INSERT with a 500 instead of a 422, and no
    # real request has ever been within orders of magnitude of the cap.
    input_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    output_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    cache_read_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    cache_write_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    cache_write_1h_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    reasoning_tokens: int = Field(default=0, ge=0, le=_MAX_TOKENS)
    # Whether ``input_tokens`` already includes the cache counts (OpenAI shape,
    # where ``cached_tokens`` is a subset of ``prompt_tokens``) or excludes them
    # (Anthropic / Claude Code shape, where the cache buckets are additive). The
    # cost calculation reads this to avoid double-counting cached tokens. Defaults
    # to the Anthropic shape, matching this endpoint's documented additive counts.
    cache_tokens_in_prompt: bool = Field(default=False)
    duration_ms: int | None = Field(default=None, ge=0, le=_MAX_TOKENS)
    session_label: str | None = Field(default=None, max_length=256, pattern=_IDENT_PATTERN)
    # Optional per-event attribution overriding the batch default. A single
    # collector feed carries many users, so per-event user_id lets one pipeline
    # serve a whole team.
    user_id: str | None = Field(default=None, max_length=256)


class ExternalEventsRequest(BaseModel):
    """A batch of imported usage events sharing a source and default user.

    ``extra="forbid"`` here mirrors the per-event schema: a stray content field at
    the batch level (e.g. a top-level ``prompt``) is a 422, not silently ignored.
    """

    model_config = ConfigDict(extra="forbid")

    source: str = Field(pattern=_SLUG_PATTERN, max_length=64)
    # Default attribution for events without their own user_id. Optional: when the
    # caller authenticates with an API key, usage binds to that key's user and this
    # may be omitted. The master key must supply it (it can name any user).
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


# Spans from the Claude Platform (a Console telemetry destination) and the Claude SDKs.
# Their usage repeats on several levels of one request's span tree, so they get their
# own mapping rather than the generic GenAI one, which would book every level.
CLAUDE_SCOPE_PREFIX = "com.anthropic."
CLAUDE_SOURCE = "claude_platform"
_CLAUDE_SDK_SCOPE_PREFIX = "com.anthropic.sdk."
# The SDKs name the cloud a Claude client reaches in their own words.
_CLAUDE_PROVIDERS = {"aws.bedrock": "bedrock", "gcp.vertex_ai": "vertexaianthropic"}


def token_count(value: Any) -> int:
    """A telemetry attribute as a token count: a non-negative integer, or 0 when it is not one."""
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
            # ``gen_ai.usage.input_tokens`` counts the cache reads and writes here,
            # unlike Claude Code's additive counts.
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
    """Map one Claude Platform or Claude SDK span onto the usage it alone accounts for.

    A request's usage repeats on its ``anthropic.messages.create`` span, the
    ``anthropic.model_request`` spans under it and its ``anthropic.compaction``
    spans, so each token is booked from one level only: the request span on the
    Messages API, which also carries its compactions' tokens, and the model
    request spans in a Managed Agents session, which has no request span with
    usage. The SDK's client span and the API's server span for one request share
    a response id, so whichever arrives second is a duplicate. Outcome evaluation
    spans carry tokens but no model to price them by, and are not booked.

    ``span_key`` identifies the span itself (its trace and span ids), for the rows
    that have no response id to key on.
    """
    events: list[ExternalUsageEvent | None] = []
    if name == "anthropic.messages.create":
        response_id = attrs.get("gen_ai.response.id")
        if not response_id:
            return []
        model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model")
        # A streamed response's SDK span splits out only the cache writes made before
        # the first output token, so its 1h share is left unknown; the write total is whole.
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
        # Compaction tokens are outside the request's ``gen_ai.usage.*`` counts and
        # carry no cache breakdown, so their cached share bills at the input rate.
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
    """A usage event read off an exported span, before an export's events are booked."""

    source: str
    event: ExternalUsageEvent
    # The OTel trace and span id it was read from.
    span_key: tuple[str, str]
    # Whether its id is the response's own, which another span of the same call can carry.
    names_response: bool = True


def one_booking_per_response(
    read: list[ReadUsage],
) -> tuple[list[tuple[str, ExternalUsageEvent]], dict[tuple[str, str], tuple[str, str]]]:
    """The usage events to book, one per response, and each one's span, keyed by its source and id.

    Spans of one response would each book it. A Claude SDK or Claude API span's booking is
    kept over any other, the one that splits out its 1-hour cache writes first; among the
    rest, the one reporting the most tokens. An event whose id is not a response's is never
    merged. A booking's span is the one it was read from, or for a Claude response the
    first span it was read from, so its cost reaches that span's session.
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
    """An imported event as it was priced, for the session it names to show what it cost."""

    source_event_id: str
    session_label: str | None
    timestamp: datetime
    cost: Decimal
    source: str
    # USD per million tokens on each meter (``input``, ``output``, ``cache_read``,
    # ``cache_write``) for this event, a threshold tier applied; a cache meter with
    # no rate of its own bills at the input rate. Empty for a flat per-request rate.
    rates: Mapping[str, Decimal]


def _priced_at(pricing: ModelPricing, usage: BillableUsage, at: datetime) -> AppliedRate:
    """``pricing`` at the rules an imported event meets: its context and its own time.

    An event does not say whether it carried a video, ran over a websocket or
    ran in a batch, so a rule on any of them is skipped.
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
    cache_read, cache_write = rates.cache_read_price_per_million, rates.cache_write_price_per_million
    return {
        "input": rates.input_price_per_million,
        "output": rates.output_price_per_million,
        "cache_read": rates.input_price_per_million if cache_read is None else cache_read,
        "cache_write": rates.input_price_per_million if cache_write is None else cache_write,
    }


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
    """Resolve the user an imported event is attributed to, returning (user, error).

    Mirrors the request-path binding rule (see resolve_user_id): the master key may
    name any user, but an API key binds usage to its own user. Naming a different
    user through an API key is rejected (strict) or ignored (lenient) so a key can
    never attribute cost to someone else.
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
    """Candidate pricing keys, canonical then legacy, matching find_model_pricing."""
    return [f"{provider}:{model}", f"{provider}/{model}"]


class BatchPricing(NamedTuple):
    """Every rate a batch could resolve against, preloaded.

    Two shapes because the two tables are two shapes: ``model_pricing`` is a
    version series per key (the newest row effective at or before the timestamp
    wins) and ``organization_model_pricing`` is a set of periods per key (the
    period containing the timestamp wins). Both are kept whole rather than
    collapsed to a rate, because a batch carries one timestamp per event.
    """

    deployment: dict[str, list[tuple[datetime, ModelPricing]]]
    overrides: dict[str, list[OverridePeriod]]


async def _load_pricing_index(
    db: AsyncSession, pairs: set[tuple[str, str]], organization_id: uuid.UUID | None
) -> BatchPricing:
    """Load every stored rate for the batch's (provider, model) pairs up front, so
    pricing is resolved in memory instead of once per event.

    A Claude Code batch carries a few models but a distinct timestamp per event, so
    a per-event ``find_model_pricing`` would issue ~one query per event (an N+1). We
    instead pull the full history for every model key in a fixed handful of queries
    and pick what applies per timestamp below; the models.dev default fallback is
    memoized in pricing_service and hits no database.

    ``organization_id`` is the importing workspace's organization, resolved from
    the authenticating key rather than from the request, exactly as the request
    path resolves it. ``None`` skips the override query entirely, but that is a
    guard rather than a common path: ``workspace.organization_id`` is NOT NULL
    and a key's workspace is a RESTRICT foreign key, so an import that reaches
    here has an organization and pays for the one extra indexed lookup whether or
    not any override exists.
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
    """Effective pricing at the event timestamp, resolved from the preloaded index.

    Mirrors ``find_model_pricing``, whole: the importing organization's own
    override, then the canonical key, then the legacy key, then the models.dev default
    (when enabled). Stored rows win over the default, and the newest row effective
    at or before the timestamp is chosen, so historical rates are honored.

    **The timestamp is the event's own, not the import's.** Usage imported today
    for last month prices at the rate that was in force last month, on both
    layers, which is what makes an imported row comparable to a gateway row from
    the same instant. Note this is about the *first* import of an event, not a
    re-import: ingest is idempotent on ``(source, source_event_id)`` and never
    updates a row, so a row's cost is settled once, by the rate table as it stood
    when that row landed.

    An override wins on either key spelling before the deployment list is
    consulted on either, because that is the order ``find_model_pricing`` applies:
    it asks ``_find_organization_override`` for all candidate keys at once and
    only falls through to ``_find_by_model_key`` when that misses.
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
    """Normalize an imported event's token counts for pricing.

    The submitter states the cached-token convention per event (the default is
    the additive Anthropic / Claude Code shape), and it is passed straight
    through to the cost core, which has no default for it. An ingest that
    stopped carrying the flag would therefore fail to compile rather than
    quietly price one shape as the other. See ``core/metered_pricing`` for what
    the two conventions are.
    """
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
        # Persist the convention the submitter stated, so a row repriced later
        # (POST /v1/usage/set-price) is priced the way it was reported rather than
        # the way its numbers happen to look. A row that arrives with no rate to
        # price it against has no billing meters for the recovery to read.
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
    rows: list[UsageLog],
    result: ExternalIngestResult,
) -> None:
    """Commit new rows; a row whose ``(source, source_event_id)`` exists is a duplicate.

    One ``ON CONFLICT DO NOTHING`` insert, so a batch repeating events that an
    earlier or concurrent import stored needs no rollback and retry. Any other
    refusal (an API key deleted mid-import, say) fails the whole statement, so the
    batch falls back to row-at-a-time inserts and only the refused rows are lost.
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
        inserted = await insert(db, rows)
        await rollup.add_rows(inserted)
        await db.commit()
    except IntegrityError:
        await db.rollback()
    else:
        result.accepted += len(inserted)
        result.duplicate += len(rows) - len(inserted)
        return

    refused = 0
    for row in rows:
        try:
            inserted = await insert(db, [row])
            await rollup.add_rows(inserted)
            await db.commit()
        except IntegrityError:
            await db.rollback()
            refused += 1
            # Reported as a duplicate: nothing the submitter could fix by
            # sending it again.
            result.duplicate += 1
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
    """Validate, price, and persist a batch of imported usage events.

    ``priced`` collects every priced event that names a session, a duplicate
    included, since the caller's own record of it is idempotent too.

    Attribution binds to the authenticated principal: the master key may name any
    user, an API key binds usage to its own user (and stamps its id on the rows).
    Never touches ``users.spend``/budgets: rows are written ``counts_toward_budget``
    False. Idempotent by ``(source, source_event_id)``.

    An API key used for import MUST be budget-exempt. Imported usage is
    retrospective, so it can never be blocked before it happens; letting it count
    toward an enforced budget would let a user silently exceed a budget we had no
    way to enforce. Requiring an exempt key keeps the invariant honest and explicit.
    The master key (admin) is always allowed and imports as observability.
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
    # A key's own ``reject_user_mismatch`` overrides the deployment-wide setting
    # here too, so the per-key override means the same thing on the import path as
    # on the request path (see resolve_user_id). Either way usage binds to the
    # key's own user, never to the one the request named.
    key_override = api_key.reject_user_mismatch if api_key is not None else None
    reject_mismatch = reject_user_mismatch if key_override is None else key_override
    key_user = str(api_key.user_id) if api_key and api_key.user_id else None
    api_key_id = api_key.id if api_key else None
    seen_in_batch: set[str] = set()
    # The key names the workspace; an imported batch under the master key is a
    # deployment-wide write and lands in the default one.
    usage_workspace_id = await resolve_workspace_id(db, api_key)

    rows: list[UsageLog] = []

    # Resolve users and pricing in bulk before the row loop, so ingestion issues a
    # fixed handful of queries regardless of batch size (no per-event N+1). Candidate
    # attribution targets are the batch default, any per-event override, and the key's
    # own user; pricing is loaded for every distinct (provider, model) at once.
    candidate_users = sorted(u for u in ({request.user_id, key_user} | {e.user_id for e in request.events}) if u)
    active_users: set[str] = set()
    # Chunked like the event-id and pricing lookups: a full batch with per-event
    # user_ids can carry more candidates than SQLite's bind-variable limit.
    for start in range(0, len(candidate_users), _IN_CHUNK):
        chunk = candidate_users[start : start + _IN_CHUNK]
        active_users.update(
            (await db.execute(select(User.user_id).where(User.user_id.in_(chunk), User.deleted_at.is_(None))))
            .scalars()
            .all()
        )
    # The organization comes off the workspace the key named, never off the
    # request: the organization decides what an event costs, so taking it from
    # something the importer controls would let one import at another
    # organization's negotiated rate.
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

        # Imported usage is always budget-exempt (counts_toward_budget=False), so
        # require_pricing does not apply: it is a budget-enforcement safety gate, and
        # there is no budget to protect here. A model with no configured price simply
        # records cost=null (the row still lands); add pricing later to see the cost.
        pricing = _resolve_pricing(pricing_index, event.provider, event.model, event.timestamp)
        row = _build_row(request.source, target_user, event, pricing, api_key_id, usage_workspace_id)
        rows.append(row)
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
