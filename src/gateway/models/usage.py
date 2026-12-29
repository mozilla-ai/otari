import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
    Uuid,
    event,
    false,
    func,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from gateway.models.base import Base, UtcDateTime
from gateway.models.memory import (
    MEMORY_PROVIDER_CALL_OUTCOMES,
    MEMORY_PROVIDER_NAME_MAX_LENGTH,
    MEMORY_PROVIDER_OPERATIONS,
    MEMORY_PROVIDER_TYPE_MAX_LENGTH,
    SOURCE_MAX_LENGTH,
    MemoryProviderCallOutcome,
    MemoryProviderOperation,
)
from gateway.models.money import UsdCost

# Mirrors ``gateway_usage_settlement.pricing_reference`` on the platform.
PRICING_REFERENCE_MAX_LENGTH = 511

StreamCutBy = Literal["provider", "client"]

# Any other value is usage imported through the external-events or OTLP ingest, which reserves this
# one so an import cannot pass as traffic served here.
SERVED_HERE_SLUG = "gateway"

# The label, not the source, tells playground rows apart from other served rows. An identifier, not
# a URL, so it keeps its value if the route moves.
PLAYGROUND_USAGE_ENDPOINT = "/v1/playground/chat/completions"

DECISIONS_ENDPOINT = "/v1/decisions"

# The endpoint label on the embedding the file search tool makes for the request it
# serves. The row joins that request's group and carries its cost, but it is a side
# call: whether the request has settled is for the request's own rows to say.
FILE_SEARCH_EMBEDDING_ENDPOINT = "/v1/embeddings/file_search"
SIDE_CALL_ENDPOINTS = (FILE_SEARCH_EMBEDDING_ENDPOINT,)


class UsageLog(Base):
    __tablename__ = "usage_logs"
    __table_args__ = (
        Index("ix_usage_logs_user_id_timestamp", "user_id", "timestamp"),
        # The global time index can walk other workspaces' entire recent history to fill one quiet workspace's page.
        Index("ix_usage_logs_workspace_timestamp", "workspace_id", "timestamp"),
        Index(
            "ix_usage_logs_workspace_tools_timestamp",
            "workspace_id",
            "timestamp",
            postgresql_where=text("CAST((billing_meters ->> 'tools') AS VARCHAR) IS NOT NULL"),
        ).ddl_if(dialect="postgresql"),
        # Status is low-cardinality; model is high-cardinality and left out on purpose.
        Index("ix_usage_logs_status_timestamp", "status", "timestamp"),
        # Serves the setup guide's has-any-request-succeeded and last-request queries: filter
        # workspace, source and status, then order by time (equality columns first).
        Index(
            "ix_usage_logs_workspace_source_status_timestamp",
            "workspace_id",
            "source",
            "status",
            "timestamp",
        ),
        # On PostgreSQL the migration also keeps statistics on the tool-meter expression, without
        # which the planner ignores the index.
        Index(
            "ix_usage_logs_workspace_offering_timestamp",
            "workspace_id",
            "provider",
            "model",
            "timestamp",
        ),
        # Idempotency for imported usage: the same (source, source_event_id) must not create a
        # second row; gateway rows keep it NULL and NULLs are distinct in SQL.
        UniqueConstraint("source", "source_event_id", name="uq_usage_logs_source_event"),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="SET NULL"), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True)

    model: Mapped[str] = mapped_column()
    provider: Mapped[str | None] = mapped_column()
    endpoint: Mapped[str] = mapped_column()

    # ``source`` is ``gateway`` for served requests and a slug (``claude_code``) for usage from POST
    # /v1/usage/external-events.
    source: Mapped[str] = mapped_column(default=SERVED_HERE_SLUG, index=True)
    source_event_id: Mapped[str | None] = mapped_column()
    source_label: Mapped[str | None] = mapped_column()
    # Bounded at intake (see ``api/routes/_request_tags.py``). Null when the request sent none and
    # on rows written before the column existed.
    tags: Mapped[dict[str, str] | None] = mapped_column(JSON)
    # The end-user identifier carried on provider calls (see
    # ``services/inference/_upstream_user.py``); null for imports, pass-through and early refusals.
    safety_identifier: Mapped[str | None] = mapped_column(String(64), index=True)
    # False for imported usage and for keys flagged ``exclude_from_budget``: recorded and in cost
    # analytics, but never written to User.spend.
    counts_toward_budget: Mapped[bool] = mapped_column(default=True)
    # True when served on a credential the deployment pays for, handed out by ``ModelProviderPort``,
    # and so charged through ``BillingPort`` where an overlay binds one.
    deployment_paid: Mapped[bool] = mapped_column(default=False, server_default=false())
    # As declared by the hosted provider or region when the row was written: a country code, ``EU``
    # or ``GLOBAL``; null where not served or nothing declared.
    data_location: Mapped[str | None] = mapped_column(String(16), default=None)

    prompt_tokens: Mapped[int | None] = mapped_column()
    completion_tokens: Mapped[int | None] = mapped_column()
    total_tokens: Mapped[int | None] = mapped_column()
    cache_read_tokens: Mapped[int | None] = mapped_column()
    cache_write_tokens: Mapped[int | None] = mapped_column()
    cache_write_1h_tokens: Mapped[int | None] = mapped_column()
    reasoning_tokens: Mapped[int | None] = mapped_column()
    # True when cache buckets are inside ``prompt_tokens`` (OpenAI shape), False when additive
    # (Anthropic shape); NULL on older rows.
    cache_tokens_in_prompt: Mapped[bool | None] = mapped_column()
    billing_meters: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    pricing_breakdown: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    # The settled amount and the accounting truth for this row. Exact to the micro-dollar; see
    # ``models/money.py``.
    cost: Mapped[Decimal | None] = mapped_column(UsdCost())
    # The per-call tool charges within ``cost``: zero where none, null where ``cost`` is null, tool
    # price lookup failed, or the row predates the column.
    tool_cost: Mapped[Decimal | None] = mapped_column(UsdCost())
    # The part of ``cost`` the deployment's account ran and charges the organization; null where
    # neither has a cost.
    deployment_paid_cost: Mapped[Decimal | None] = mapped_column(UsdCost())

    # ``pricing_source`` uses this gateway's ``PriceSource`` vocabulary or the platform's on
    # backfilled rows; ``calculated_at`` is when priced.
    pricing_source: Mapped[str | None] = mapped_column(String(32))
    pricing_reference: Mapped[str | None] = mapped_column(String(PRICING_REFERENCE_MAX_LENGTH))
    pricing_effective_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    pricing_version: Mapped[str | None] = mapped_column(String(255))
    calculated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    # One of "success", "error", "incomplete", or "absorbed"; error metrics count only "error" and
    # ``request_count`` excludes "absorbed".
    status: Mapped[str] = mapped_column()
    error_message: Mapped[str | None] = mapped_column()
    # "provider" (upstream failed after the first chunk) or "client" (caller disconnected); null
    # reads as not cut.
    stream_cut_by: Mapped[StreamCutBy | None] = mapped_column(String(16))

    # Null means a plain model, not routed; ``request_group_id`` holds the ``Otari-Request-ID`` sent
    # to the caller.
    policy_name: Mapped[str | None] = mapped_column(index=True)
    # The model as named before alias or policy resolution; null on older rows and on rows billing
    # something the caller did not name.
    requested_model: Mapped[str | None] = mapped_column()
    selection_reason: Mapped[str | None] = mapped_column()
    attempt_position: Mapped[int | None] = mapped_column()
    attempt_count: Mapped[int | None] = mapped_column()
    request_group_id: Mapped[str | None] = mapped_column(index=True)
    # Candidates the compiler dropped and why; reasons depend on the caller's allow-list and
    # country, so they cannot be recomputed later.
    routing_plan: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    # Verified by the relay against the TLS key the enclave presented before sending. Null on every
    # row the relay did not write.
    enclave_attestation: Mapped[dict[str, Any] | None] = mapped_column(JSON)

    # The provider's status when it sent one, else the gateway's own code (402 missing pricing, 422
    # tool-loop cap, 504 timeout, 502 unreachable).
    status_code: Mapped[int | None] = mapped_column()

    # The ``Otari-Error-Code`` of a gateway refusal, or the code a provider failure was classified
    # under, distinguishing failures that share a status; null on historical rows and on provider
    # failures no class fits.
    error_code: Mapped[str | None] = mapped_column()
    # The ``Otari-Error-Reason`` that narrows ``error_code`` where one code has several causes, such
    # as an empty wallet or a used-up plan behind ``insufficient_funds``. Null when none was named.
    error_reason: Mapped[str | None] = mapped_column()

    # Total server-side wall-clock in milliseconds. Null on historical rows and on write paths with
    # no meaningful duration (batch jobs, provider-never-reached rejections).
    latency_ms: Mapped[int | None] = mapped_column()

    provider_latency_ms: Mapped[int | None] = mapped_column()

    # Milliseconds from request start to the first streamed chunk; on a routing plan the serving row
    # includes earlier attempts' setup time.
    ttft_ms: Mapped[int | None] = mapped_column()

    # The gateway's own share of ``latency_ms`` and ``ttft_ms`` (the ``otari`` metric of ``Server-
    # Timing``); null with no dispatch.
    dispatch_ms: Mapped[int | None] = mapped_column()

    api_key = relationship("APIKey", back_populates="usage_logs")
    user = relationship("User", back_populates="usage_logs")


def _one_of(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


class MemoryProviderCall(Base):
    """One call Otari made to a memory provider it does not run: which, for whom, how long, and what came of it.

    Written off the request path in batches, so a recall is never held up by its own metering. It keeps no
    content and no credential: the operation, the outcome, how many items came back, and the cost where the
    operator set the provider a rate, priced when the call was made. ``cost`` is null where there was no rate
    or the call reached no answer the provider could bill, so a sum of it never invents a price. A priced row is
    charged to its budgets in the same transaction that writes it, so the two never drift apart.

    The provider's name and type are kept as they were, so a row outlives the provider it names.
    """

    __tablename__ = "memory_provider_calls"
    __table_args__ = (
        CheckConstraint(_one_of("operation", MEMORY_PROVIDER_OPERATIONS), name="check_memory_provider_calls_operation"),
        CheckConstraint(_one_of("outcome", MEMORY_PROVIDER_CALL_OUTCOMES), name="check_memory_provider_calls_outcome"),
        # Every read is one window of some workspaces.
        Index("ix_memory_provider_calls_workspace_created_at", "workspace_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspace.id", ondelete="CASCADE"))
    # Cleared, not cascaded, when the provider is removed: what it was called is kept below.
    provider_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("memory_providers.id", ondelete="SET NULL"), index=True
    )
    provider_name: Mapped[str] = mapped_column(String(MEMORY_PROVIDER_NAME_MAX_LENGTH))
    provider_type: Mapped[str] = mapped_column(String(MEMORY_PROVIDER_TYPE_MAX_LENGTH))
    operation: Mapped[MemoryProviderOperation] = mapped_column(String(16))
    outcome: Mapped[MemoryProviderCallOutcome] = mapped_column(String(16))
    latency_ms: Mapped[int] = mapped_column()
    # How many items a recall or search returned; null for every other operation.
    results: Mapped[int | None] = mapped_column()
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    # The member the call ran as, whose budgets its cost was charged to; null for a call about a whole workspace.
    member_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("user.id", ondelete="SET NULL"), index=True)
    # The trace id of the session the call served, which the savings experiment deals into arms.
    session_id: Mapped[str | None] = mapped_column(String(SOURCE_MAX_LENGTH))
    cost: Mapped[Decimal | None] = mapped_column(UsdCost())
    # Whether ``cost`` was charged to the budgets of the key, member and workspace that caused it, in the
    # transaction that wrote the row. False for a key exempt from budgets, as on a usage row.
    counts_toward_budget: Mapped[bool] = mapped_column(default=True, server_default=true())
    created_at: Mapped[datetime] = mapped_column(
        UtcDateTime(), default=lambda: datetime.now(UTC), server_default=func.now()
    )


# An absent value in a ``usage_hourly`` key column. The key is a primary key, and
# both PostgreSQL and SQLite treat NULLs as distinct in one, so a missing model,
# provider, user, key or status code is stored as this rather than as NULL.
ROLLUP_NONE = ""
ROLLUP_NO_STATUS_CODE = 0


class UsageHourly(Base):
    """The usage log summed by UTC hour and by every column a summary groups or filters by.

    Built by the usage rollup worker once an hour has closed, so a summary over a
    long window reads cells rather than every row in it. Every measure is a plain sum, so cells add up to
    any window of whole hours; whatever depends on a row's status (requests, errors,
    the latency average, unpriced rows) is read with ``status`` from the key.

    ``api_key_id`` and ``user_id`` keep their ids after deletion, where the usage
    log's own columns are set to NULL, so readers check which still exist and fold
    missing ones into the absent group.
    """

    __tablename__ = "usage_hourly"
    __table_args__ = (
        # The worker rebuilds a span of hours across every workspace, which the key
        # (workspace first) cannot narrow.
        Index("ix_usage_hourly_hour", "hour"),
    )

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    # Hours since the Unix epoch, so the bucket compares and divides the same way
    # on every dialect: a day is ``hour // 24``.
    hour: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    # The columns below, which a request can make arbitrarily long, as one value: a digest on
    # PostgreSQL, whose btree entries are capped near 2.7 kB, and the values themselves on SQLite.
    cell_key: Mapped[str] = mapped_column(primary_key=True)
    model: Mapped[str] = mapped_column()
    provider: Mapped[str] = mapped_column()
    user_id: Mapped[str] = mapped_column()
    api_key_id: Mapped[str] = mapped_column()
    source: Mapped[str] = mapped_column()
    endpoint: Mapped[str] = mapped_column()
    status: Mapped[str] = mapped_column()
    status_code: Mapped[int] = mapped_column()
    counts_toward_budget: Mapped[bool] = mapped_column()
    deployment_paid: Mapped[bool] = mapped_column()

    rows: Mapped[int] = mapped_column(BigInteger)
    cost: Mapped[Decimal] = mapped_column(UsdCost())
    prompt_tokens: Mapped[int] = mapped_column(BigInteger)
    completion_tokens: Mapped[int] = mapped_column(BigInteger)
    total_tokens: Mapped[int] = mapped_column(BigInteger)
    cache_read_tokens: Mapped[int] = mapped_column(BigInteger)
    cache_write_tokens: Mapped[int] = mapped_column(BigInteger)
    cache_write_1h_tokens: Mapped[int] = mapped_column(BigInteger)
    reasoning_tokens: Mapped[int] = mapped_column(BigInteger)
    billed_input_tokens: Mapped[int] = mapped_column(BigInteger)
    billed_output_tokens: Mapped[int] = mapped_column(BigInteger)
    billed_cache_read_tokens: Mapped[int] = mapped_column(BigInteger)
    billed_cache_write_tokens: Mapped[int] = mapped_column(BigInteger)
    # Summed and counted apart, so an average over any set of cells is exact.
    latency_ms_sum: Mapped[int] = mapped_column(BigInteger)
    latency_ms_count: Mapped[int] = mapped_column(BigInteger)
    # Rows that still need a price (see ``UsageTotals.unpriced_requests``), whatever
    # their status; the summary counts the successful ones.
    needs_pricing: Mapped[int] = mapped_column(BigInteger)
    deployment_paid_cost: Mapped[Decimal] = mapped_column(UsdCost())


class UsageHourlyCoverage(Base):
    """The hours ``usage_hourly`` holds every row of, from ``from_hour`` up to ``through_hour``: one row, absent
    until the first hours are built.
    """

    __tablename__ = "usage_hourly_coverage"

    id: Mapped[int] = mapped_column(primary_key=True)
    from_hour: Mapped[int] = mapped_column(BigInteger)
    through_hour: Mapped[int] = mapped_column(BigInteger)


class AgentTelemetry(Base):
    __tablename__ = "agent_telemetry"
    __table_args__ = (
        UniqueConstraint("source", "dedup_key", name="uq_agent_telemetry_source_dedup"),
        Index("ix_agent_telemetry_user_id_timestamp", "user_id", "timestamp"),
        Index("ix_agent_telemetry_series_timestamp", "series_key", "timestamp"),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="SET NULL"), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True)
    name: Mapped[str] = mapped_column()
    tool_name: Mapped[str | None] = mapped_column()
    decision: Mapped[str | None] = mapped_column()
    success: Mapped[bool | None] = mapped_column()
    duration_ms: Mapped[int | None] = mapped_column()
    status_code: Mapped[int | None] = mapped_column()
    prompt_length: Mapped[int | None] = mapped_column()
    source: Mapped[str] = mapped_column(index=True)
    session_label: Mapped[str | None] = mapped_column()
    dedup_key: Mapped[str] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))

    # ``value`` is stored as OTLP reported it (running total or increment per ``temporality``) and
    # reads do the delta arithmetic.
    kind: Mapped[str | None] = mapped_column()
    value: Mapped[float | None] = mapped_column()
    temporality: Mapped[str | None] = mapped_column()
    series_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    series_key: Mapped[str | None] = mapped_column()


class AgentTelemetryUserBarrier(Base):
    """Erasure sets ``erased_at`` and deletes in one transaction and each write locks the user's
    row, so an export admitted before erasure is refused.
    """

    __tablename__ = "agent_telemetry_user_barriers"

    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True)
    erased_at: Mapped[datetime | None] = mapped_column(UtcDateTime())


TASK_REPO_MAX_LENGTH = 200
TASK_BRANCH_MAX_LENGTH = 255


class UsageTaskContext(Base):
    """A usage row belongs to the latest context at or before its time; keyed by the session trace
    id; not a billing source.
    """

    __tablename__ = "usage_task_contexts"
    __table_args__ = (
        Index("ix_usage_task_contexts_workspace_task", "workspace_id", "repo", "branch"),
        Index("ix_usage_task_contexts_observed_at", "observed_at"),
    )

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    observed_at: Mapped[datetime] = mapped_column(UtcDateTime(), primary_key=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    repo: Mapped[str] = mapped_column(String(TASK_REPO_MAX_LENGTH))
    branch: Mapped[str] = mapped_column(String(TASK_BRANCH_MAX_LENGTH))


class UsageTaskBudget(Base):
    """What one user means to spend on one branch of one repository.

    A row is a budget the user set by hand. It is advice an agent reads, never a
    limit a request is checked against.
    """

    __tablename__ = "usage_task_budgets"

    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True
    )
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), primary_key=True, index=True)
    repo: Mapped[str] = mapped_column(String(TASK_REPO_MAX_LENGTH), primary_key=True)
    branch: Mapped[str] = mapped_column(String(TASK_BRANCH_MAX_LENGTH), primary_key=True)
    limit_usd: Mapped[Decimal] = mapped_column(UsdCost())
    updated_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))


# Registered by the composition root: the provider domain owns that answer.
_data_location_of: Callable[[str], str | None] | None = None


def configure_usage_data_location(resolver: Callable[[str], str | None] | None) -> None:
    global _data_location_of  # noqa: PLW0603
    _data_location_of = resolver


@event.listens_for(UsageLog, "init")
def _stamp_data_location(_row: UsageLog, _args: object, kwargs: dict[str, Any]) -> None:
    """Built in the serving request, so the lookup reflects what the serving credential declared
    then and later changes never reach the row; a row naming its location keeps it.
    """
    if kwargs.get("deployment_paid") and kwargs.get("provider") and "data_location" not in kwargs:
        if _data_location_of is not None:
            kwargs["data_location"] = _data_location_of(kwargs["provider"])
