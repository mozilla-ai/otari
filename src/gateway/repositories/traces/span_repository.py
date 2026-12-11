"""Data access for ``trace_spans``. Flushes, never commits; a span once stored changes only by losing its content."""

import uuid
from collections.abc import Collection, Sequence
from datetime import datetime
from typing import Any, Never

from sqlalchemy import ColumnElement, Select, exists, func, select, tuple_, update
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
    """Match a trace, keyed by the outer query's columns, that holds a span on any of ``models``.

    The probe seeks on the ``(workspace_id, trace_id)`` prefix of ``ix_trace_spans_trace_start`` and
    filters ``model`` on the rows it finds there.
    """
    return exists().where(
        TraceSpan.workspace_id == workspace_id, TraceSpan.trace_id == trace_id, TraceSpan.model.in_(list(models))
    )


def holding_content(workspace_id: uuid.UUID, limit: int) -> Select[uuid.UUID, str, str]:
    """The keys of up to ``limit`` of the workspace's spans that still hold content.

    NOTE: ``ix_trace_spans_workspace_sealed`` is partial on ``content_sealed IS NOT
    NULL`` and serves this only while the query implies that predicate. Loosening or
    changing it drops the index, and clearing a workspace's content then scans every
    span it has already cleared.
    """
    return (
        select(TraceSpan.workspace_id, TraceSpan.trace_id, TraceSpan.span_id)
        .where(TraceSpan.workspace_id == workspace_id, TraceSpan.content_sealed.is_not(None))
        .limit(limit)
    )


class SpanRepository(BaseRepository[TraceSpan, Never, Never]):
    """Insert a trace's spans once each, and read them back in start order."""

    def __init__(self, uow: UnitOfWork) -> None:
        super().__init__(uow, TraceSpan)

    async def clear_content(self, workspace_id: uuid.UUID, *, limit: int) -> int:
        """Drop the sealed content of up to ``limit`` spans in the workspace, returning how many held any."""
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
        """Stage the spans not stored yet, in one statement, and return the keys of those it inserted.

        ``ON CONFLICT DO NOTHING ... RETURNING`` answers with only the rows that went
        in, so a repeated span is skipped without failing the batch and the caller
        grows a trace's totals by exactly what is new. Rows go in key order, so two
        writers cannot lock the same spans in opposite orders.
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
        """Return up to ``limit`` of a trace's spans, earliest first.

        A client-run tool has no start, so it sorts by its end, which is when the
        request carrying its result arrived.
        """
        result = await self.db.execute(
            select(TraceSpan)
            .where(TraceSpan.workspace_id == workspace_id, TraceSpan.trace_id == trace_id)
            .order_by(func.coalesce(TraceSpan.start_time, TraceSpan.end_time).nulls_last(), TraceSpan.span_id)
            .limit(limit)
        )
        return result.scalars().all()

    async def private_traces(self, keys: Collection[tuple[uuid.UUID, str]]) -> set[tuple[uuid.UUID, str]]:
        """Which of ``keys``, as ``(workspace, trace)``, hold a model request served inside an attested enclave."""
        if not keys:
            return set()
        result = await self.db.execute(
            select(TraceSpan.workspace_id, TraceSpan.trace_id)
            .where(
                tuple_(TraceSpan.workspace_id, TraceSpan.trace_id).in_(list(keys)),
                TraceSpan.kind == "llm",
                TraceSpan.attributes["otari.private_inference"].as_boolean().is_(True),
            )
            .distinct()
        )
        return {(row.workspace_id, row.trace_id) for row in result}

    async def models_of(self, keys: Collection[TraceKey]) -> list[tuple[uuid.UUID, str, str, int, datetime | None]]:
        """Each model id these traces' spans name, with the tokens those spans carried and when it was first used.

        One grouped read for the whole page, seeking on the ``(workspace_id, trace_id)``
        prefix of ``ix_trace_spans_trace_start``. Every span that names a model counts,
        a failed attempt included, as the list's model filter matches it.
        """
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

    async def trace_of_request(self, workspace_ids: Collection[uuid.UUID] | None, request_id: str) -> TraceKey | None:
        """Return the key of the trace holding a gateway request's spans, or None when none is stored.

        ``workspace_ids`` is the read's scope: None is every workspace, an empty set none.
        """
        conditions = [TraceSpan.request_id == request_id]
        if workspace_ids is not None:
            if not workspace_ids:
                return None
            conditions.append(TraceSpan.workspace_id.in_(list(workspace_ids)))
        result = await self.db.execute(select(TraceSpan.workspace_id, TraceSpan.trace_id).where(*conditions).limit(1))
        row = result.first()
        return (row[0], row[1]) if row is not None else None
