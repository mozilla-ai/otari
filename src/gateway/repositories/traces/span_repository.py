import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any, Never

from sqlalchemy import ColumnElement, Select, case, exists, func, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import InstrumentedAttribute

from gateway.core.sql import dialect_name
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.traces import TraceSpan
from gateway.repositories.base_repository import BaseRepository
from gateway.types.traces import TraceKey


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
        move = TraceSpan.attributes["otari.routing.move"].as_string()
        first_choice_cost = TraceSpan.attributes["otari.routing.first_choice_cost"].as_float()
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
        """Steps are left out: a failed step's failure is the span inside it that failed. A failure another
        attempt recovered is its own group."""
        if not keys:
            return []
        recovered = func.coalesce(TraceSpan.recovered, False)
        result = await self.db.execute(
            select(
                TraceSpan.workspace_id,
                TraceSpan.trace_id,
                TraceSpan.kind,
                TraceSpan.error_class,
                TraceSpan.error_code,
                TraceSpan.error_reason,
                recovered,
                func.count(),
            )
            .where(
                tuple_(TraceSpan.workspace_id, TraceSpan.trace_id).in_(sorted(keys)),
                TraceSpan.outcome == "error",
                TraceSpan.kind != "step",
            )
            .group_by(
                TraceSpan.workspace_id,
                TraceSpan.trace_id,
                TraceSpan.kind,
                TraceSpan.error_class,
                TraceSpan.error_code,
                TraceSpan.error_reason,
                recovered,
            )
        )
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
