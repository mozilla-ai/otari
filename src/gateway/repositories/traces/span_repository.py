import uuid
from collections.abc import AsyncIterator, Collection, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any, Never

from sqlalchemy import ColumnElement, Select, and_, case, exists, func, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import InstrumentedAttribute, aliased

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.traces import TraceSpan
from gateway.repositories.base_repository import BaseRepository
from gateway.types.trace_activity import StoredCall, StoredToolRun
from gateway.types.traces import TraceKey

# Few enough that requests this process is serving run between them.
_CALLS_PER_PART = 1_000


def has_span_on_models(
    workspace_id: InstrumentedAttribute[uuid.UUID], trace_id: InstrumentedAttribute[str], models: Collection[str]
) -> ColumnElement[bool]:
    return exists().where(
        TraceSpan.workspace_id == workspace_id, TraceSpan.trace_id == trace_id, TraceSpan.model.in_(list(models))
    )


def traces_of_request(request_id: str) -> Select[uuid.UUID, str]:
    return select(TraceSpan.workspace_id, TraceSpan.trace_id).where(TraceSpan.request_id == request_id)


def holding_content(workspace_id: uuid.UUID, limit: int) -> Select[uuid.UUID, str, str]:
    """ix_trace_spans_workspace_sealed is partial on content_sealed IS NOT NULL; the query must
    imply that predicate or clearing content scans every span.
    """
    return (
        select(TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.span_id)
        .where(TraceSpan.workspace_id == workspace_id, TraceSpan.content_sealed.is_not(None))
        .limit(limit)
    )


class SpanRepository(BaseRepository[TraceSpan, Never, Never]):
    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, TraceSpan)

    async def clear_content(self, workspace_id: uuid.UUID, *, limit: int) -> int:
        result = await self.db.execute(
            update(TraceSpan)
            .where(
                tuple_(TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.span_id).in_(
                    holding_content(workspace_id, limit)
                )
            )
            .values(content_sealed=None)
        )
        return int(getattr(result, "rowcount", 0) or 0)

    async def insert_new(self, rows: Sequence[dict[str, Any]]) -> set[tuple[uuid.UUID, str, str]]:
        """ON CONFLICT DO NOTHING ... RETURNING answers with only new rows, so a repeated span is
        skipped and totals grow by exactly what is new.
        """
        if not rows:
            return set()
        insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
        ordered = sorted(rows, key=lambda row: (str(row["workspace_id"]), row["trace_id"], row["span_id"]))
        result = await self.db.execute(
            insert(TraceSpan)
            .values(ordered)
            .on_conflict_do_nothing(index_elements=[TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.span_id])
            .returning(TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.span_id)
        )
        inserted = {(row[0], row[1], row[2]) for row in result.all()}
        await self.db.flush()
        return inserted

    async def for_trace(self, workspace_id: uuid.UUID, trace_id: str, *, limit: int) -> Sequence[TraceSpan]:
        """A client-run tool has no start, so it sorts by its end, when the request carrying its
        result arrived.
        """
        result = await self.db.execute(
            select(TraceSpan)
            .where(TraceSpan.workspace_id == workspace_id, TraceSpan.trace_id == trace_id)
            .order_by(func.coalesce(TraceSpan.start_time, TraceSpan.end_time).nulls_last(), TraceSpan.span_id)
            .limit(limit)
        )
        return result.scalars().all()

    async def model_calls(
        self, sessions: Select[uuid.UUID, str], *, limit: int
    ) -> AsyncIterator[tuple[TraceKey, list[StoredCall]]]:
        """The model calls of those sessions, one session at a time and newest first, without what they said."""
        matched = sessions.subquery()
        result = await self.db.stream(
            select(
                TraceSpan.workspace_id,
                TraceSpan.trace_id,
                TraceSpan.span_id,
                TraceSpan.kind,
                TraceSpan.origin,
                case((TraceSpan.cancelled.is_(True), "cancelled"), else_=TraceSpan.outcome),
                TraceSpan.operation,
                TraceSpan.start_time,
                TraceSpan.end_time,
                TraceSpan.model,
                TraceSpan.provider,
                TraceSpan.input_tokens,
                TraceSpan.output_tokens,
                TraceSpan.cache_read_tokens,
                TraceSpan.cache_write_tokens,
                TraceSpan.cost_snapshot,
                TraceSpan.request_id,
                TraceSpan.otel_span_id,
                TraceSpan.recovered,
            )
            .join(
                matched,
                and_(TraceSpan.workspace_id == matched.c.workspace_id, TraceSpan.trace_id == matched.c.trace_id),
            )
            .where(TraceSpan.kind == "llm")
            .order_by(TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.start_time.desc())
            .limit(limit)
        )
        held: TraceKey | None = None
        calls: list[StoredCall] = []
        async for rows in result.partitions(_CALLS_PER_PART):
            for workspace_id, trace_id, *call in rows:
                if held != (workspace_id, trace_id):
                    if held is not None:
                        yield held, calls
                    held, calls = (workspace_id, trace_id), []
                calls.append(StoredCall(*call))
        if held is not None:
            yield held, calls

    async def tool_runs(
        self, sessions: Select[uuid.UUID, str], *, start: datetime, end: datetime, limit: int
    ) -> AsyncIterator[list[StoredToolRun]]:
        """The tool calls of those sessions from ``start`` to ``end``, newest first, without the blocked ones."""
        matched = sessions.subquery()
        asker, reported = aliased(TraceSpan), aliased(TraceSpan)
        # A tool the provider ran has no times of its own, only those of the call it ran in.
        asked = (
            select(asker.end_time)
            .where(
                asker.workspace_id == TraceSpan.workspace_id,
                asker.trace_id == TraceSpan.trace_id,
                asker.span_id == TraceSpan.parent_span_id,
            )
            .scalar_subquery()
        )
        at = func.coalesce(TraceSpan.start_time, TraceSpan.end_time, asked)
        # The gateway stores a call the model asked for, and the agent that ran it can report the same one. The
        # agent knows whether it ran.
        is_reported = exists().where(
            TraceSpan.origin == "gateway",
            reported.workspace_id == TraceSpan.workspace_id,
            reported.trace_id == TraceSpan.trace_id,
            reported.tool_call_id == TraceSpan.tool_call_id,
            reported.kind == "tool",
            reported.origin == "otlp",
        )
        result = await self.db.stream(
            select(
                TraceSpan.workspace_id,
                TraceSpan.trace_id,
                TraceSpan.span_id,
                TraceSpan.tool_name,
                TraceSpan.attributes["otari.mcp.server"].as_string(),
                at,
            )
            .join(
                matched,
                and_(TraceSpan.workspace_id == matched.c.workspace_id, TraceSpan.trace_id == matched.c.trace_id),
            )
            .where(TraceSpan.kind == "tool", TraceSpan.outcome != "blocked", at >= start, at < end, ~is_reported)
            .order_by(at.desc(), TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.span_id)
            .limit(limit)
        )
        async for rows in result.partitions(_CALLS_PER_PART):
            yield [StoredToolRun(*row) for row in rows]

    async def refused_tools(self, sessions: Select[uuid.UUID, str], *, limit: int) -> set[tuple[uuid.UUID, str, str]]:
        """The newest tool calls an agent said were refused in a span of its own, by workspace, trace and span."""
        matched = sessions.subquery()
        result = await self.db.execute(
            select(TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.parent_span_id)
            .join(
                matched,
                and_(TraceSpan.workspace_id == matched.c.workspace_id, TraceSpan.trace_id == matched.c.trace_id),
            )
            .where(
                TraceSpan.kind != "tool",
                TraceSpan.parent_span_id.is_not(None),
                TraceSpan.attributes["otari.tool.decision"].as_string() == "reject",
            )
            .order_by(func.coalesce(TraceSpan.start_time, TraceSpan.end_time).desc())
            .limit(limit)
        )
        return {(row[0], row[1], str(row[2])) for row in result.all()}

    async def session_flags(self, keys: Collection[TraceKey]) -> dict[TraceKey, tuple[bool, int]]:
        if not keys:
            return {}
        private = TraceSpan.attributes["otari.private_inference"].as_boolean().is_(True)
        unpriced = (TraceSpan.origin == "gateway") & (TraceSpan.outcome == "ok") & TraceSpan.cost_snapshot.is_(None)
        result = await self.db.execute(
            select(
                TraceSpan.workspace_id,
                TraceSpan.trace_id,
                func.max(case((private, 1), else_=0)),
                func.count().filter(unpriced),
            )
            .where(
                tuple_(TraceSpan.workspace_id, TraceSpan.trace_id).in_(list(keys)),
                TraceSpan.kind == "llm",
                private | unpriced,
            )
            .group_by(TraceSpan.workspace_id, TraceSpan.trace_id)
        )
        return {(row[0], row[1]): (bool(row[2]), int(row[3])) for row in result}

    async def routing_of(self, keys: Collection[TraceKey]) -> list[tuple[uuid.UUID, str, str, int, Decimal]]:
        """Per trace and routing move: how many requests made it, and what they cost over the first choice."""
        if not keys:
            return []
        move = func.coalesce(
            TraceSpan.routing_attributes["otari.routing.move"].as_string(),
            TraceSpan.attributes["otari.routing.move"].as_string(),
        )
        first_choice_cost = func.coalesce(
            TraceSpan.routing_attributes["otari.routing.first_choice_cost"].as_float(),
            TraceSpan.attributes["otari.routing.first_choice_cost"].as_float(),
        )
        extra = func.sum(
            case(
                (
                    first_choice_cost.is_not(None) & TraceSpan.cost_snapshot.is_not(None),
                    TraceSpan.cost_snapshot - first_choice_cost,
                ),
                else_=0,
            )
        )
        result = await self.db.execute(
            select(TraceSpan.workspace_id, TraceSpan.trace_id, move, func.count(), extra)
            .where(
                tuple_(TraceSpan.workspace_id, TraceSpan.trace_id).in_(sorted(keys)),
                TraceSpan.kind == "llm",
                move.is_not(None),
            )
            .group_by(TraceSpan.workspace_id, TraceSpan.trace_id, move)
        )
        return [(row[0], row[1], str(row[2]), int(row[3]), Decimal(str(row[4] or 0))) for row in result.all()]

    async def errors_of(
        self, keys: Collection[TraceKey]
    ) -> list[tuple[uuid.UUID, str, str, str | None, str | None, str | None, bool, int]]:
        if not keys:
            return []
        other = aliased(TraceSpan)
        same_trace = (other.workspace_id == TraceSpan.workspace_id) & (other.trace_id == TraceSpan.trace_id)
        same_request = other.request_id == TraceSpan.request_id

        # A provider may answer before settlement or response handling fails.
        def successful(kind: str) -> ColumnElement[bool]:
            return exists().where(
                same_trace, same_request, other.origin == "gateway", other.kind == kind, other.outcome == "ok"
            )

        recovered = successful("llm") & successful("step")
        child_failed = exists().where(
            same_trace,
            (same_request | (other.parent_span_id == TraceSpan.span_id)),
            other.kind != "step",
            other.outcome == "error",
            other.recovered.is_not(True),
        )
        continued = (TraceSpan.kind == "llm") & TraceSpan.recovered.is_(True)
        failures = (
            select(
                TraceSpan.workspace_id,
                TraceSpan.trace_id,
                TraceSpan.kind,
                TraceSpan.error_class,
                TraceSpan.error_code,
                TraceSpan.error_reason,
                (continued & recovered).label("recovered"),
                case(
                    (TraceSpan.kind == "llm", func.coalesce(TraceSpan.request_id, TraceSpan.span_id)),
                    else_=TraceSpan.span_id,
                ).label("identity"),
            )
            .where(
                tuple_(TraceSpan.workspace_id, TraceSpan.trace_id).in_(sorted(keys)),
                TraceSpan.outcome == "error",
                (TraceSpan.kind != "step") | ~child_failed,
                ~continued | recovered,
            )
            .subquery()
        )
        groups = [
            failures.c.workspace_id,
            failures.c.trace_id,
            failures.c.kind,
            failures.c.error_class,
            failures.c.error_code,
            failures.c.error_reason,
            failures.c.recovered,
        ]
        result = await self.db.execute(select(*groups, func.count(failures.c.identity.distinct())).group_by(*groups))
        return [(row[0], row[1], row[2], row[3], row[4], row[5], bool(row[6]), int(row[7])) for row in result.all()]

    async def models_of(self, keys: Collection[TraceKey]) -> list[tuple[uuid.UUID, str, str, int, datetime | None]]:
        if not keys:
            return []
        tokens = func.sum(func.coalesce(TraceSpan.input_tokens, 0) + func.coalesce(TraceSpan.output_tokens, 0))
        result = await self.db.execute(
            select(
                TraceSpan.workspace_id,
                TraceSpan.trace_id,
                TraceSpan.model,
                tokens,
                func.min(func.coalesce(TraceSpan.start_time, TraceSpan.end_time)),
            )
            .where(
                tuple_(TraceSpan.workspace_id, TraceSpan.trace_id).in_(sorted(keys)),
                TraceSpan.model.is_not(None),
            )
            .group_by(TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.model)
        )
        return [(row[0], row[1], str(row[2]), int(row[3] or 0), row[4]) for row in result.all()]
