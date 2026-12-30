from __future__ import annotations

import asyncio
import dataclasses
import math
import uuid
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from gateway.core.sql import utc_bound
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.traces_exceptions import (
    GuardrailDigestMismatchError,
    GuardrailVersionLimitError,
    RequestTraceNotFoundError,
    TraceActivityWindowError,
    TraceActivityWindowFullError,
    TraceAmbiguousError,
    TraceContentShareForbiddenError,
    TraceContentShareNotFoundError,
    TraceNotFoundError,
)
from gateway.log_config import logger
from gateway.models.traces import (
    Trace,
    TraceBreakGlassRead,
    TraceContentRead,
    TraceContentShare,
    TraceGuardrailDefinition,
    TraceSpan,
)
from gateway.repositories.traces import TraceGrowth, TraceKey, TracesRepositories
from gateway.services.traces._activity import ActivityFold, ToolFold
from gateway.services.traces._collector import CALL_ID_DIGEST, call_id_digest
from gateway.services.traces._content import SealItem, SpanContent
from gateway.services.traces._native_tools import is_native_tool
from gateway.services.traces._reading import MAX_SPANS_PER_READ, counted_errors, counted_once, trace_view
from gateway.types.trace_activity import (
    ActivitySession,
    SessionTask,
    SessionTasksOf,
    TraceActivity,
    TraceActivityTools,
)
from gateway.types.trace_views import TraceView
from gateway.types.traces import (
    MAX_SESSION_ERROR_GROUPS,
    TRACE_BUCKET_DURATION,
    USAGE_OPERATION,
    BreakGlass,
    BreakGlassKind,
    BreakGlassRead,
    ContentAccess,
    ContentCapture,
    ContentRead,
    ContentReader,
    ContentShare,
    GuardrailDefinition,
    ModelLabel,
    SearchChargeLine,
    SessionErrors,
    SessionModel,
    SessionOwners,
    SettledCharges,
    ShareAudience,
    SpanRecord,
    TraceBucket,
    TraceBucketGrain,
    TraceDetail,
    TraceFilter,
    TracePage,
    TraceScope,
    TraceSort,
    TraceSummary,
    TraceWrite,
    WriteResult,
)
from otari_agent.domain.definitions import GateDefinition, definition_digest, gates_from_body

ERASURE_MARGIN = timedelta(minutes=10)
# An older write is refused whole, however long its upload or request stalled.
MAX_WRITE_AGE = timedelta(hours=24)
# Kept an hour past the oldest storable write, which absorbs the clock of the replica deleting it.
ERASURE_KEPT_FOR = MAX_WRITE_AGE + timedelta(hours=1)

CLEAR_CONTENT_BATCH = 5_000
# Smaller than the content batch because each row it holds is one a write of that user's spans waits
# on.
FORGET_ERASURES_BATCH = 1_000

READ_RECORDED_EVERY = timedelta(hours=1)
SHARE_LATEST_READS = 10

# Each bucket is joined against every session it overlaps; a dashboard preset asks for at most 60
# and its "All" keeps two years.
MAX_SERIES_BUCKETS = 720
MAX_GUARDRAIL_VERSIONS_PER_WORKSPACE = 1_000
ACTIVITY_DEFAULT_WINDOW = timedelta(hours=24)
# A quarter of a year of heavy use is about half of either. A session past the first on its own
# is read that far, newest calls first.
MAX_ACTIVITY_SPANS = 500_000
MAX_ACTIVITY_SESSIONS = 5_000
# Keeps the arithmetic on a caller's bound inside what a datetime can hold.
_EARLIEST_ACTIVITY_END = datetime(1970, 1, 1, tzinfo=UTC)


OrganizationContextWindowOf = Callable[[str | None, str, uuid.UUID | None], int | None]

ModelNamer = Callable[[Collection[str]], Mapping[str, ModelLabel]]


class TraceService:
    """A write is idempotent on (workspace_id, trace_id, span_id); a span whose trace belongs to
    another user is rejected, never merged.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        repositories: TracesRepositories,
        content: SpanContent,
        owners: SessionOwners,
        context_window_of: OrganizationContextWindowOf,
        name_models: ModelNamer,
        charges: SettledCharges | None = None,
        session_tasks: SessionTasksOf | None = None,
    ) -> None:
        self._uow = uow
        self._charges = charges
        self._session_tasks = session_tasks
        self._content = content
        self._owners = owners
        self._context_window_of = context_window_of
        self._name_models = name_models
        self._traces = repositories.traces
        self._spans = repositories.spans
        self._definitions = repositories.definitions
        self._shares = repositories.shares
        self._barriers = repositories.barriers
        self._erasures = repositories.erasures
        self._break_glass = repositories.break_glass

    async def write(self, traces: Sequence[TraceWrite]) -> WriteResult:
        """Statements run in key order, so two writers sharing traces lock them in the same order."""
        written_at = datetime.now(UTC)
        # Sealed before the block, so a key source's round trip holds no connection.
        sealed = await self._seal(traces)
        async with self._uow:
            # First, so a user's erasure on any replica waits for this write to commit and deletes
            # it, or this write sees the erasure and stores nothing.
            erased = await self._erasures.lock({trace.user_id for trace in traces if trace.user_id is not None})
            # Then, so a workspace turning content off or deleting it waits for this write to
            # commit, or this write sees the new generation.
            generations = await self._barriers.lock(
                {trace.workspace_id for trace, held in zip(traces, sealed, strict=True) if held}
            )
            # Asked under both locks, which removing a member and turning content off each take, so
            # content is kept only for a current member.
            keeping = await self._owners.content_kept_for(
                {(trace.workspace_id, trace.user_id) for trace, held in zip(traces, sealed, strict=True) if held}
            )
            new_traces: dict[TraceKey, dict[str, Any]] = {}
            for trace in traces:
                # An erased user's write creates nothing, not even the session it names.
                if not _refused(trace, erased, written_at):
                    new_traces.setdefault(_key(trace), _new_trace(trace, written_at))
            await self._traces.create_absent(list(new_traces.values()))
            # Read after creating, so a trace a concurrent writer created first is
            # judged by the owner it actually has.
            holders = await self._traces.holders(new_traces.keys())

            rejected = 0
            kept: list[tuple[TraceWrite, list[SpanRecord]]] = []
            renames: dict[TraceKey, str] = {}
            rows: dict[tuple[uuid.UUID, str, str], dict[str, Any]] = {}
            for trace, held in zip(traces, sealed, strict=True):
                spans = _unique_spans(trace.spans)
                holder = holders.get(_key(trace))
                if _refused(trace, erased, written_at) or holder is None or holder[0] != trace.user_id:
                    rejected += len(spans)
                    continue
                kept.append((trace, spans))
                if trace.rename and trace.name is not None:
                    renames[_key(trace)] = trace.name
                for span in spans:
                    rows.setdefault(
                        (trace.workspace_id, trace.trace_id, span.span_id),
                        # The write whose row this is supplies its content, never another write of the batch.
                        _span_values(
                            trace,
                            span,
                            held
                            if _current(trace, generations) and (trace.workspace_id, trace.user_id) in keeping
                            else {},
                        ),
                    )
            inserted = await self._spans.insert_new(list(rows.values()))

            accepted = duplicate = 0
            grown: dict[TraceKey, list[SpanRecord]] = defaultdict(list)
            for trace, spans in kept:
                for span in spans:
                    key = (trace.workspace_id, trace.trace_id, span.span_id)
                    if key in inserted:
                        # Claimed once, so a span repeated across this batch's writes counts once.
                        inserted.discard(key)
                        grown[_key(trace)].append(span)
                        accepted += 1
                    else:
                        duplicate += 1
            await self._traces.add_totals(
                [
                    _growth(key, grown.get(key, []), written_at, renames.get(key))
                    for key in grown.keys() | renames.keys()
                ]
            )
        return WriteResult(accepted=accepted, duplicate=duplicate, rejected=rejected)

    async def content_generation(self, workspace_id: uuid.UUID) -> int:
        """Read before whether content is on at all."""
        async with self._uow:
            return await self._barriers.generation(workspace_id)

    async def routed_content(
        self, workspace_id: uuid.UUID, user_id: str | None, *, tool_output: bool
    ) -> ContentCapture | None:
        """Read after the generation, so a workspace that turns content off meanwhile keeps nothing;
        run in a savepoint so a failed read spares the step.
        """
        async with self._uow.savepoint():
            generation = await self._barriers.generation(workspace_id)
            kept = await self._owners.content_kept(workspace_id, user_id)
        if not kept.keeps:
            return None
        return ContentCapture(generation=generation, tool_output=tool_output and kept.tool_output)

    async def stop_content(self, workspace_id: uuid.UUID) -> None:
        async with self._uow:
            await self._barriers.advance(workspace_id)

    async def forget_content(self, workspace_id: uuid.UUID) -> int:
        """The generation moves on first, in its own block, so every write holding content has
        committed before clearing starts.
        """
        async with self._uow:
            await self._barriers.advance(workspace_id)
        cleared = 0
        while True:
            async with self._uow:
                batch = await self._spans.clear_content(workspace_id, limit=CLEAR_CONTENT_BATCH)
            cleared += batch
            if batch < CLEAR_CONTENT_BATCH:
                return cleared

    async def _seal(self, traces: Sequence[TraceWrite]) -> list[dict[str, str]]:
        """Per write, so a rejected or stale write cannot supply the content of a row another write
        of the batch stores.
        """
        items = [
            SealItem(span.content, trace.workspace_id, trace.trace_id, span.span_id)
            for trace in traces
            if trace.content_generation is not None
            for span in trace.spans
            if span.content
        ]
        values = iter(await self._content.seal_many(items))
        sealed: list[dict[str, str]] = []
        for trace in traces:
            held: dict[str, str] = {}
            if trace.content_generation is not None:
                for span in trace.spans:
                    if span.content:
                        value = next(values)
                        if value is not None:
                            held.setdefault(span.span_id, value)
            sealed.append(held)
        return sealed

    async def search(
        self, scope: TraceScope, filters: TraceFilter, *, limit: int, offset: int, sort: TraceSort = TraceSort()
    ) -> TracePage:
        async with self._uow:
            rows = await self._traces.page(scope.reach, filters, limit=limit + 1, offset=offset, sort=sort)
            items = await self._summaries(rows[:limit])
            keys = [(item.workspace_id, item.trace_id) for item in items]
            used = await self._spans.models_of(keys)
            failed = await self._spans.errors_of(keys)
        return TracePage(
            items=items, has_more=len(rows) > limit, models=self._session_models(used), errors=_session_errors(failed)
        )

    def _session_models(
        self, used: Sequence[tuple[uuid.UUID, str, str, int, datetime | None]]
    ) -> dict[TraceKey, tuple[SessionModel, ...]]:
        labels = self._name_models({model for _, _, model, _, _ in used})
        folded: dict[TraceKey, dict[str, _FoldedModel]] = defaultdict(dict)
        for workspace_id, trace_id, model, tokens, first in used:
            label = labels.get(model) or ModelLabel(group=model, name=model, maker=None)
            group = folded[(workspace_id, trace_id)].setdefault(label.group, _FoldedModel(label))
            group.tokens += tokens
            group.first = min(group.first, _utc(first) if first is not None else _NEVER)
            if (tokens, model) > (group.busiest_tokens, group.busiest):
                group.busiest, group.busiest_tokens = model, tokens
        return {
            key: tuple(
                SessionModel(model=group.busiest, name=group.label.name, maker=group.label.maker)
                for group in sorted(groups.values(), key=lambda group: (-group.tokens, group.first, group.label.name))
            )
            for key, groups in folded.items()
        }

    async def activity(self, scope: TraceScope, filters: TraceFilter, *, retention_days: int) -> TraceActivity:
        """What the model calls of every session the list would give for the window came to.

        ``end`` defaults to now and never passes it, ``start`` defaults to a day before ``end``, and the
        window is at most ``retention_days`` long. One that holds too much starts later, with what is newest.
        """
        start, end = _activity_window(filters, retention_days)
        window = dataclasses.replace(filters, start=start, end=end)
        async with self._uow:
            newest = await self._traces.active(scope.reach, window, limit=MAX_ACTIVITY_SESSIONS + 1)
            sessions, start = _with_room(newest, start)
            if start > end:
                raise TraceActivityWindowFullError
            tasks: Sequence[SessionTask] = ()
            if sessions and self._session_tasks is not None:
                tasks = await self._session_tasks(
                    {session.workspace_id for session in sessions}, {session.trace_id for session in sessions}
                )
            # Folded off the loop: the process serving this also serves inference.
            fold = ActivityFold(sessions, tasks)
            if sessions:
                matching = self._traces.matching(scope.reach, dataclasses.replace(window, start=start))
                async for key, calls in self._spans.model_calls(matching, limit=MAX_ACTIVITY_SPANS):
                    await asyncio.to_thread(fold.add, key, calls)
        activity = await asyncio.to_thread(fold.result, start, end)
        return dataclasses.replace(activity, organization_id=scope.organization_id)

    async def activity_tools(
        self, scope: TraceScope, filters: TraceFilter, *, retention_days: int
    ) -> TraceActivityTools:
        """The tools those sessions ran within the window, which is bounded as ``activity`` bounds it."""
        start, end = _activity_window(filters, retention_days)
        async with self._uow:
            matching = self._traces.matching(scope.reach, dataclasses.replace(filters, start=start, end=end))
            fold = ToolFold(await self._spans.refused_tools(matching, limit=MAX_ACTIVITY_SPANS))
            read = 0
            async for runs in self._spans.tool_runs(matching, start=start, end=end, limit=MAX_ACTIVITY_SPANS):
                await asyncio.to_thread(fold.add, runs)
                read += len(runs)
                if read == MAX_ACTIVITY_SPANS:
                    start = _just_after(runs[-1].at)
        tools = await asyncio.to_thread(fold.result, start, end)
        return dataclasses.replace(tools, organization_id=scope.organization_id)

    async def count(self, scope: TraceScope, filters: TraceFilter) -> int:
        async with self._uow:
            return await self._traces.count_matching(scope.reach, filters)

    async def count_by_user(self, scope: TraceScope, filters: TraceFilter) -> list[tuple[str, int]]:
        """Return how many of the scope's traces match, per user, as ``(user_id, count)``."""
        async with self._uow:
            return await self._traces.count_by_user(scope.reach, filters)

    async def get(
        self,
        scope: TraceScope,
        trace_id: str,
        *,
        span_limit: int,
        workspace_id: uuid.UUID | None = None,
        break_glass: BreakGlass | None = None,
    ) -> TraceDetail | None:
        """A trace in another tenant's workspace reads as absent, never forbidden; break_glass
        records the opening first, so a failed record opens nothing.
        """
        now = datetime.now(UTC)
        async with self._uow:
            rows = await self._traces.find(scope.reach, trace_id, workspace_id=workspace_id)
            if not rows:
                return None
            if len(rows) > 1:
                raise TraceAmbiguousError(trace_id)
            row = rows[0]
            [summary] = await self._summaries([row])
            spans = list(await self._spans.for_trace(row.workspace_id, row.trace_id, limit=span_limit + 1))
            records = [_span_record(span) for span in spans[:span_limit]]
            digests = {
                digest for span in records if isinstance(digest := span.attributes.get("otari.policy.digest"), str)
            }
            definitions = await self._definitions.for_digests(row.workspace_id, digests)
            sealed = any(span.content_sealed for span in spans[:span_limit])
            access: ContentAccess = "owner" if scope.reads_content_of(row.user_id) else "none"
            share = None
            if break_glass is not None:
                await self._break_glass.record(
                    break_glass,
                    workspace_id=row.workspace_id,
                    trace_id=row.trace_id,
                    session_user_id=row.user_id,
                )
                # Ids only: the reason is the reader's own prose, and stays in the record.
                logger.info(
                    "Break-glass opening of a session's content: kind=%s workspace=%s trace=%s reader=%s",
                    break_glass.kind,
                    row.workspace_id,
                    row.trace_id,
                    break_glass.reader_user_id,
                )
                access = "break_glass"
            elif access == "none" and sealed and scope.reader is not None and scope.reader.audiences:
                share = await self._shares.active(row.workspace_id, row.trace_id, scope.reader.audiences)
                # A share lasts only while its owner belongs, and is ended for good rather than
                # revived on a return.
                if share is not None and not await self._owners.is_member(row.workspace_id, row.user_id):
                    await self._shares.revoke(share, now)
                    share = None
                if share is not None:
                    access = "share"
                    # Once an hour per reader, so a page polling an active session is one read, not one a poll.
                    await self._shares.record_read(
                        share,
                        row.user_id,
                        scope.reader.user_id,
                        scope.reader.email,
                        unless_since=now - READ_RECORDED_EVERY,
                    )
        # Break-glass opens its keys afresh, bypassing the shared cache, so the key source records
        # each opening.
        keys_opened: dict[Any, bytes] | None = {} if access == "break_glass" else None
        for position, span in enumerate(spans[:span_limit]):
            if not span.content_sealed:
                continue
            if access == "none":
                records[position] = dataclasses.replace(records[position], content_private=True)
                continue
            content = await self._content.open(
                span.content_sealed,
                workspace_id=span.workspace_id,
                trace_id=span.trace_id,
                span_id=span.span_id,
                keys_opened=keys_opened,
            )
            records[position] = dataclasses.replace(records[position], content=content)
        returned_ids = {record.span_id for record in records}
        records = [record for record in records if not is_native_tool(record) or record.parent_span_id in returned_ids]
        return TraceDetail(
            summary=summary,
            spans=tuple(records),
            truncated=len(spans) > span_limit,
            definitions=tuple(_definition(definition) for definition in definitions),
            content_access=access,
            content_share=_share(share) if share is not None else None,
        )

    async def break_glass_detail(
        self, scope: TraceScope, trace_id: str, *, break_glass: BreakGlass, workspace_id: uuid.UUID | None = None
    ) -> TraceView:
        stored = await self.get(
            scope, trace_id, span_limit=MAX_SPANS_PER_READ, workspace_id=workspace_id, break_glass=break_glass
        )
        if stored is None:
            raise TraceNotFoundError(trace_id)
        return trace_view(stored, now=datetime.now(UTC), charge_lines=await self._charge_lines(stored))

    async def break_glass_reads(
        self, *, organization_id: uuid.UUID | None, kind: BreakGlassKind | None, limit: int, offset: int = 0
    ) -> tuple[tuple[BreakGlassRead, ...], bool]:
        async with self._uow:
            rows = list(
                await self._break_glass.page(organization_id=organization_id, kind=kind, limit=limit + 1, offset=offset)
            )
        return tuple(_break_glass_read(row) for row in rows[:limit]), len(rows) > limit

    async def expire_erasures(self, *, now: datetime) -> int:
        """A batch per block, so a write holding a user's row waits for one batch; each starts past
        the last user taken so remade rows cannot stall it.
        """
        cutoff = now - ERASURE_MARGIN - ERASURE_KEPT_FOR
        forgotten = 0
        after: str | None = None
        while True:
            async with self._uow:
                batch, after = await self._erasures.forget_erased_before(
                    cutoff, limit=FORGET_ERASURES_BATCH, after=after
                )
            forgotten += batch
            if after is None:
                return forgotten

    async def share_content(
        self,
        scope: TraceScope,
        trace_id: str,
        *,
        audience: ShareAudience,
        note: str | None,
        workspace_id: uuid.UUID | None = None,
    ) -> ContentShare:
        """An audience already reading keeps its share, so sharing twice leaves one share to end;
        its note becomes the one given here.
        """
        reader = _owner(scope)
        async with self._uow:
            # Taken first so on SQLite the block writes before it reads; the lock also makes the
            # read below decisive, since no other request can add a share.
            await self._erasures.lock([str(reader.user_id)])
            row = await self._owned(scope, trace_id, workspace_id)
            if not await self._owners.is_member(row.workspace_id, row.user_id):
                raise TraceContentShareForbiddenError
            running = await self._shares.active(row.workspace_id, row.trace_id, (audience,))
            if running is not None:
                await self._shares.renote(running, note)
                return _share(running)
            share = await self._shares.add(
                workspace_id=row.workspace_id,
                trace_id=row.trace_id,
                audience=audience,
                note=note,
                shared_by_user_id=reader.user_id,
            )
            return _share(share)

    async def end_shares_of(self, user_id: uuid.UUID) -> None:
        """Under the lock making a share takes, so none is made in between; a reactivated account
        gets none back.
        """
        async with self._uow:
            await self._erasures.lock([str(user_id)])
            await self._shares.revoke_all_by(user_id, datetime.now(UTC))

    async def content_shares(
        self,
        scope: TraceScope,
        trace_id: str,
        *,
        limit: int,
        offset: int = 0,
        workspace_id: uuid.UUID | None = None,
    ) -> tuple[tuple[ContentShare, ...], bool]:
        _owner(scope)
        async with self._uow:
            row = await self._owned(scope, trace_id, workspace_id)
            shares = list(await self._shares.for_trace(row.workspace_id, row.trace_id, limit=limit + 1, offset=offset))
            ids = [share.id for share in shares[:limit]]
            reads = await self._shares.latest_reads(ids, per_share=SHARE_LATEST_READS)
            counts = await self._shares.read_counts(ids)
        by_share: dict[uuid.UUID, list[ContentRead]] = defaultdict(list)
        for read in reads:
            if read.share_id is not None:
                by_share[read.share_id].append(_read(read))
        page = tuple(_share(share, tuple(by_share[share.id]), counts.get(share.id, 0)) for share in shares[:limit])
        return page, len(shares) > limit

    async def content_share_reads(
        self,
        scope: TraceScope,
        trace_id: str,
        share_id: uuid.UUID,
        *,
        limit: int,
        offset: int = 0,
        workspace_id: uuid.UUID | None = None,
    ) -> tuple[tuple[ContentRead, ...], bool]:
        _owner(scope)
        async with self._uow:
            row = await self._owned(scope, trace_id, workspace_id)
            if await self._shares.find(row.workspace_id, row.trace_id, share_id) is None:
                raise TraceContentShareNotFoundError(str(share_id))
            reads = list(await self._shares.reads_page(share_id, limit=limit + 1, offset=offset))
        return tuple(_read(read) for read in reads[:limit]), len(reads) > limit

    async def end_content_share(
        self, scope: TraceScope, trace_id: str, share_id: uuid.UUID, *, workspace_id: uuid.UUID | None = None
    ) -> None:
        _owner(scope)
        async with self._uow:
            row = await self._owned(scope, trace_id, workspace_id)
            share = await self._shares.find(row.workspace_id, row.trace_id, share_id)
            if share is None:
                raise TraceContentShareNotFoundError(str(share_id))
            await self._shares.revoke(share, datetime.now(UTC))

    async def _owned(self, scope: TraceScope, trace_id: str, workspace_id: uuid.UUID | None) -> Trace:
        rows = await self._traces.find(scope.reach, trace_id, workspace_id=workspace_id)
        if not rows:
            raise TraceNotFoundError(trace_id)
        if len(rows) > 1:
            raise TraceAmbiguousError(trace_id)
        if not scope.owns(rows[0].user_id):
            raise TraceContentShareForbiddenError
        return rows[0]

    async def record_definition(self, workspace_id: uuid.UUID, gates: Sequence[GateDefinition], digest: str) -> str:
        """The fingerprint is recomputed from the gates and must match the one sent, so a version is
        never stored under another's name.
        """
        if definition_digest(gates) != digest:
            raise GuardrailDigestMismatchError()
        async with self._uow:
            await self._definitions.lock_workspace(workspace_id)
            if (
                not await self._definitions.for_digests(workspace_id, (digest,))
                and await self._definitions.count_for_workspace(workspace_id) >= MAX_GUARDRAIL_VERSIONS_PER_WORKSPACE
            ):
                raise GuardrailVersionLimitError(MAX_GUARDRAIL_VERSIONS_PER_WORKSPACE)
            await self._definitions.insert_absent(workspace_id, digest, [dataclasses.asdict(gate) for gate in gates])
        return digest

    async def series(
        self, scope: TraceScope, filters: TraceFilter, *, bucket: TraceBucketGrain
    ) -> tuple[TraceBucket, ...]:
        grain = TRACE_BUCKET_DURATION[bucket]
        async with self._uow:
            oldest, newest = await self._traces.activity_bounds(scope.reach, filters)
            if oldest is None or newest is None:
                return ()
            lower = filters.start or oldest
            upper = filters.end or newest + timedelta(microseconds=1)
            starts = _bucket_starts(lower, upper, grain, MAX_SERIES_BUCKETS)
            rows = await self._traces.count_active(scope.reach, filters, starts=starts, grain=grain)
            return tuple(
                TraceBucket(bucket=start.strftime("%Y-%m-%dT%H:%M:%SZ"), succeeded=ok, failed=bad)
                for start, ok, bad in rows
            )

    async def detail(self, scope: TraceScope, trace_id: str, *, workspace_id: uuid.UUID | None = None) -> TraceView:
        stored = await self.get(scope, trace_id, span_limit=MAX_SPANS_PER_READ, workspace_id=workspace_id)
        if stored is None:
            raise TraceNotFoundError(trace_id)
        organization_id = await self._owners.organization_of(stored.summary.workspace_id)
        return trace_view(
            stored,
            now=datetime.now(UTC),
            context_window_of=lambda provider, model: self._context_window_of(provider, model, organization_id),
            charge_lines=await self._charge_lines(stored),
        )

    async def _charge_lines(self, stored: TraceDetail) -> Mapping[str, tuple[SearchChargeLine, ...]]:
        attempts = [span.span_id for span in stored.spans if span.kind == "llm" and span.origin == "gateway"]
        if self._charges is None or not attempts:
            return {}
        return await self._charges.search_lines(stored.summary.workspace_id, attempts)

    async def for_request(self, scope: TraceScope, request_id: str) -> TraceSummary:
        async with self._uow:
            row = await self._traces.find_of_request(scope.reach, request_id)
            if row is None:
                raise RequestTraceNotFoundError(request_id)
            [summary] = await self._summaries([row])
            return summary

    async def _summaries(self, rows: Sequence[Trace]) -> tuple[TraceSummary, ...]:
        """One lookup for all, so the list, a session's detail and a request's lookup agree."""
        keys = [(row.workspace_id, row.trace_id) for row in rows]
        flags = await self._spans.session_flags(keys)
        moves: dict[TraceKey, dict[str, int]] = defaultdict(dict)
        extra: dict[TraceKey, Decimal] = defaultdict(Decimal)
        for workspace_id, trace_id, move, count, over in await self._spans.routing_of(keys):
            moves[(workspace_id, trace_id)][move] = count
            extra[(workspace_id, trace_id)] += over
        return tuple(
            dataclasses.replace(
                _summary(row),
                private=flags.get((row.workspace_id, row.trace_id), (False, 0))[0],
                unpriced_count=flags.get((row.workspace_id, row.trace_id), (False, 0))[1],
                fallback_count=moves[(row.workspace_id, row.trace_id)].get("fallback", 0),
                pinned_count=moves[(row.workspace_id, row.trace_id)].get("pinned", 0),
                routed_count=moves[(row.workspace_id, row.trace_id)].get("routed", 0),
                routing_extra_cost=extra[(row.workspace_id, row.trace_id)],
            )
            for row in rows
        )

    async def purge_user(self, user_id: str) -> int:
        async with self._uow:
            await self._erasures.erase(user_id, datetime.now(UTC))
            await self._break_glass.forget_session_user(user_id)
            await self._shares.forget_session_user(user_id)
            return await self._traces.delete_for_user(user_id)

    async def expire(self, *, idle_before: datetime, started_before: datetime) -> int:
        """The second bound ends a session a client keeps alive: its id then starts a new trace."""
        async with self._uow:
            return await self._traces.delete_expired(idle_before=idle_before, started_before=started_before)


def _activity_window(filters: TraceFilter, retention_days: int) -> tuple[datetime, datetime]:
    now = datetime.now(UTC)
    end = max(min(utc_bound(filters.end) or now, now), _EARLIEST_ACTIVITY_END)
    start = utc_bound(filters.start) or end - ACTIVITY_DEFAULT_WINDOW
    if start > end:
        raise TraceActivityWindowError
    return max(start, end - timedelta(days=retention_days)), end


def _with_room(newest: list[ActivitySession], start: datetime) -> tuple[list[ActivitySession], datetime]:
    """The sessions one answer has room for, and when it starts so that none active after that is left out."""
    room = MAX_ACTIVITY_SPANS
    for number, session in enumerate(newest):
        room -= session.span_count
        if number and (room < 0 or number == MAX_ACTIVITY_SESSIONS):
            start = _just_after(session.last_activity_at)
            return [one for one in newest[:number] if one.last_activity_at >= start], start
    return newest, start


def _just_after(moment: datetime) -> datetime:
    """The next whole millisecond, since that is what an answer gives its start in."""
    return moment.replace(microsecond=moment.microsecond // 1000 * 1000) + timedelta(milliseconds=1)


def _bucket_starts(lower: datetime, upper: datetime, grain: timedelta, limit: int) -> list[datetime]:
    lower, upper = _utc(lower), _utc(upper)
    if lower >= upper:
        return []
    step = grain.total_seconds()
    first = datetime.fromtimestamp((lower.timestamp() // step) * step, tz=UTC)
    total = math.ceil((upper - first) / grain)
    return [first + grain * index for index in range(max(0, total - limit), total)]


_NEVER = datetime.max.replace(tzinfo=UTC)


@dataclasses.dataclass
class _FoldedModel:
    label: ModelLabel
    tokens: int = 0
    first: datetime = _NEVER
    busiest: str = ""
    busiest_tokens: int = -1


def _utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _span_moment(span: SpanRecord, written_at: datetime) -> tuple[datetime, datetime]:
    earliest = span.start_time or span.end_time or written_at
    return earliest, span.end_time or earliest


def _unique_spans(spans: Sequence[SpanRecord]) -> list[SpanRecord]:
    seen: dict[str, SpanRecord] = {}
    for span in spans:
        seen.setdefault(span.span_id, span)
    return list(seen.values())


def _new_trace(trace: TraceWrite, written_at: datetime) -> dict[str, Any]:
    moments = [_span_moment(span, written_at) for span in trace.spans if not is_native_tool(span)] or [
        (written_at, written_at)
    ]
    return {
        "workspace_id": trace.workspace_id,
        "trace_id": trace.trace_id,
        "user_id": trace.user_id,
        "api_key_id": trace.api_key_id,
        "session_source": trace.session_source,
        "harness": trace.harness,
        "client_language": trace.client_language,
        "client_version": trace.client_version,
        "name": trace.name,
        "started_at": min(earliest for earliest, _ in moments),
        "last_activity_at": max(latest for _, latest in moments),
    }


def _key(trace: TraceWrite) -> TraceKey:
    return (trace.workspace_id, trace.trace_id)


def _growth(key: TraceKey, spans: list[SpanRecord], written_at: datetime, name: str | None = None) -> TraceGrowth:
    moments = [_span_moment(span, written_at) for span in spans if not is_native_tool(span)]
    llm = [span for span in spans if span.kind == "llm"]
    calls = counted_once(llm)
    errors = counted_errors(spans)
    return TraceGrowth(
        workspace_id=key[0],
        trace_id=key[1],
        steps=sum(1 for span in spans if span.kind == "step"),
        spans=sum(1 for span in spans if span.operation != USAGE_OPERATION),
        errors=len(errors),
        # A tool's error goes back to the model, which usually carries on; a failed MCP connection
        # is not a tool's and does fail the session.
        failing_errors=len(counted_errors([span for span in spans if span.kind != "tool"])),
        input_tokens=sum(span.input_tokens or 0 for span in calls),
        output_tokens=sum(span.output_tokens or 0 for span in calls),
        cost=sum((span.cost_snapshot or Decimal(0) for span in llm), Decimal(0)),
        earliest=min((earliest for earliest, _ in moments), default=None),
        latest=max((latest for _, latest in moments), default=None),
        name=name,
    )


def _span_values(trace: TraceWrite, span: SpanRecord, sealed: dict[str, str]) -> dict[str, Any]:
    # Older readers reject unfamiliar outcomes and attribute keys during a rolling upgrade.
    extra = {
        key: value
        for key, value in span.attributes.items()
        if key.startswith(
            (
                "otari.routing.first_choice",
                "otari.routing.rate.",
                "otari.routing.move",
                "otari.routing.reason",
                "otari.stream.cut_by",
            )
        )
    }
    return {
        "workspace_id": trace.workspace_id,
        "trace_id": trace.trace_id,
        "span_id": span.span_id,
        "parent_span_id": span.parent_span_id,
        "kind": span.kind,
        "origin": span.origin,
        "name": span.name,
        "operation": span.operation,
        "start_time": span.start_time,
        "end_time": span.end_time,
        "duration_ms": span.duration_ms,
        "outcome": "unknown" if span.outcome == "cancelled" else span.outcome,
        "cancelled": span.outcome == "cancelled",
        "recovered": span.recovered,
        "error_class": span.error_class,
        "error_code": span.error_code,
        "error_reason": span.error_reason,
        "opens_turn": span.opens_turn,
        "model": span.model,
        "provider": span.provider,
        "input_tokens": span.input_tokens,
        "output_tokens": span.output_tokens,
        "cache_read_tokens": span.cache_read_tokens,
        "cache_write_tokens": span.cache_write_tokens,
        "reasoning_tokens": span.reasoning_tokens,
        "cost_snapshot": span.cost_snapshot,
        "tool_name": span.tool_name,
        "tool_type": span.tool_type,
        "tool_call_id": span.tool_call_id,
        "request_id": span.request_id,
        "otel_trace_id": span.otel_trace_id,
        "otel_span_id": span.otel_span_id,
        "attributes": {k: v for k, v in span.attributes.items() if k not in extra} or None,
        "routing_attributes": extra or None,
        "content_sealed": sealed.get(span.span_id),
    }


def _stored_call_id(row: TraceSpan) -> str | None:
    if row.tool_call_id is None or CALL_ID_DIGEST.fullmatch(row.tool_call_id):
        return row.tool_call_id
    return call_id_digest(row.workspace_id, row.tool_call_id)


def _span_record(row: TraceSpan) -> SpanRecord:
    return SpanRecord(
        span_id=row.span_id,
        kind=row.kind,
        origin=row.origin,
        name=row.name,
        outcome="cancelled" if row.cancelled else row.outcome,
        parent_span_id=row.parent_span_id,
        operation=row.operation,
        start_time=row.start_time,
        end_time=row.end_time,
        duration_ms=row.duration_ms,
        recovered=row.recovered,
        error_class=row.error_class,
        error_code=row.error_code,
        error_reason=row.error_reason,
        opens_turn=row.opens_turn,
        model=row.model,
        provider=row.provider,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cache_read_tokens=row.cache_read_tokens,
        cache_write_tokens=row.cache_write_tokens,
        reasoning_tokens=row.reasoning_tokens,
        cost_snapshot=row.cost_snapshot,
        tool_name=row.tool_name,
        tool_type=row.tool_type,
        tool_call_id=_stored_call_id(row),
        request_id=row.request_id,
        otel_trace_id=row.otel_trace_id,
        otel_span_id=row.otel_span_id,
        attributes={**(row.attributes or {}), **(row.routing_attributes or {})},
    )


def _refused(trace: TraceWrite, erased: dict[str, datetime | None], written_at: datetime) -> bool:
    """The age bound is what lets an erased user's row be deleted at all: an older write would find
    no erasure to refuse it.
    """
    return written_at - trace.captured_at > MAX_WRITE_AGE or _erased_since(trace, erased)


def _erased_since(trace: TraceWrite, erased: dict[str, datetime | None]) -> bool:
    """ERASURE_MARGIN absorbs the difference between replicas' clocks, at the cost of refusing a
    recreated user's first spans for that long.
    """
    at = erased.get(trace.user_id) if trace.user_id is not None else None
    return at is not None and trace.captured_at < at + ERASURE_MARGIN


def _current(trace: TraceWrite, generations: dict[uuid.UUID, int]) -> bool:
    return trace.content_generation is not None and generations.get(trace.workspace_id) == trace.content_generation


def _owner(scope: TraceScope) -> ContentReader:
    if scope.reader is None:
        raise TraceContentShareForbiddenError
    return scope.reader


def _break_glass_read(row: TraceBreakGlassRead) -> BreakGlassRead:
    return BreakGlassRead(
        id=row.id,
        kind=row.kind,  # type: ignore[arg-type]
        organization_id=row.organization_id,
        workspace_id=row.workspace_id,
        trace_id=row.trace_id,
        session_user_id=row.session_user_id,
        reader_user_id=row.reader_user_id,
        reader_email=row.reader_email,
        reason=row.reason,
        reference=row.reference,
        read_at=row.read_at,
    )


def _read(row: TraceContentRead) -> ContentRead:
    return ContentRead(reader_user_id=row.reader_user_id, reader_email=row.reader_email, read_at=row.read_at)


def _share(row: TraceContentShare, reads: tuple[ContentRead, ...] = (), read_count: int = 0) -> ContentShare:
    return ContentShare(
        id=row.id,
        audience=row.audience,  # type: ignore[arg-type]
        note=row.note,
        created_at=row.created_at,
        revoked_at=row.revoked_at,
        reads=reads,
        read_count=read_count,
    )


def _definition(row: TraceGuardrailDefinition) -> GuardrailDefinition:
    return GuardrailDefinition(digest=row.digest, gates=gates_from_body(row.gates))


def _summary(row: Trace) -> TraceSummary:
    return TraceSummary(
        workspace_id=row.workspace_id,
        trace_id=row.trace_id,
        user_id=row.user_id,
        api_key_id=row.api_key_id,
        session_source=row.session_source,
        harness=row.harness,
        client_language=row.client_language,
        client_version=row.client_version,
        name=row.name,
        started_at=row.started_at,
        last_activity_at=row.last_activity_at,
        step_count=row.step_count,
        span_count=row.span_count,
        error_count=row.error_count,
        input_tokens=row.input_tokens,
        output_tokens=row.output_tokens,
        cost_snapshot=row.cost_snapshot,
    )


def _session_errors(
    failed: Sequence[tuple[uuid.UUID, str, str, str | None, str | None, str | None, bool, int]],
) -> dict[TraceKey, tuple[SessionErrors, ...]]:
    grouped: dict[TraceKey, list[SessionErrors]] = {}
    for workspace_id, trace_id, kind, error_class, error_code, error_reason, recovered, count in failed:
        grouped.setdefault((workspace_id, trace_id), []).append(
            SessionErrors(
                kind=kind,
                error_class=error_class,
                error_code=error_code,
                error_reason=error_reason,
                count=count,
                recovered=recovered,
            )
        )
    # A tool's error goes back to the model, and a recovered failure was answered, so what failed the session leads.
    return {
        key: tuple(
            sorted(groups, key=lambda group: (group.recovered, group.kind == "tool", -group.count))[
                :MAX_SESSION_ERROR_GROUPS
            ]
        )
        for key, groups in grouped.items()
    }
