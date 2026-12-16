"""The usage domain's reads, each in a block of its own on the Unit of Work it was built with."""

import uuid
from collections.abc import Collection
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from gateway.core.metered_pricing import quantize_cost
from gateway.core.sql import utc_iso
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.usage_and_telemetry_exceptions import UsageSeriesTooLongError
from gateway.repositories.usage_and_telemetry import (
    ServedTraffic,
    TaskContextRepository,
    UsageFilters,
    UsageLogRepository,
    UsageRollupRepository,
    UsageScope,
)
from gateway.schemas.usage_and_telemetry import (
    Bucket,
    Receipt,
    ReceiptDetail,
    ReceiptList,
    ReceiptModel,
    ReceiptSession,
    RequestSettlement,
    SeriesGroupBy,
    SummaryDimension,
    UsageEntry,
    UsageErrorCodeRow,
    UsageGroupedSeries,
    UsageGroupRow,
    UsageSummary,
    UsageTotals,
)
from gateway.services.api_keys import ApiKeyService
from gateway.services.organizations import UserAccess
from gateway.services.traces import SessionRef
from gateway.services.usage_and_telemetry._model_groups import grouped_models
from gateway.services.usage_and_telemetry._search_lines import search_charge_lines
from gateway.services.usage_and_telemetry._speed import (
    SPEED_SAMPLE_CAP,
    SPEED_WINDOW,
    OfferingSpeed,
    speed_by_selector,
)
from gateway.services.usage_and_telemetry._window import (
    MAX_SERIES_POINTS,
    SERIES_TOP_N,
    dense_series,
    error_class_for,
    resolve_window,
)
from gateway.types.traces import SearchChargeLine

# How many rows each breakdown returns before the remainder is folded into a
# single synthesized "other" row (so the tables still reconcile with the totals).
_BREAKDOWN_TOP_N = 100

# Sessions (``source_label``) are an order of magnitude higher-cardinality than
# models or users: one agent workload can open hundreds of them in a month, and
# the interesting signal is a long-ish head ("which tasks burned the budget"),
# not just the top few. Give that dimension a deeper cap so the head is not
# swallowed by the "other" fold.
_SESSION_BREAKDOWN_TOP_N = 250

# Every breakdown a summary can compute, mapped to its top-N cap. A dimension name
# is the ``by_<name>`` response field it fills, so a caller reads the selector and
# the payload with one vocabulary.
_SUMMARY_DIMENSIONS: dict[str, int] = {
    "model": _BREAKDOWN_TOP_N,
    "user": _BREAKDOWN_TOP_N,
    "api_key": _BREAKDOWN_TOP_N,
    "source": _BREAKDOWN_TOP_N,
    "source_label": _SESSION_BREAKDOWN_TOP_N,
    "endpoint": _BREAKDOWN_TOP_N,
    "provider": _BREAKDOWN_TOP_N,
}

# The failure taxonomy (``errors_by_status_code``) is a GROUP BY pass like the
# breakdowns above, but it groups failures by status code rather than spend by a
# dimension, so it is selectable by name without living in _SUMMARY_DIMENSIONS.
# It is the one dimension whose response field is not ``by_<name>``.
_ERROR_TAXONOMY_DIMENSION = "status_code"
_TOOL_DIMENSION = "tool"
_ALL_SUMMARY_DIMENSIONS: set[str] = set(_SUMMARY_DIMENSIONS) | {_ERROR_TAXONOMY_DIMENSION, _TOOL_DIMENSION}

# A grouped series names its dimension by the column; a breakdown by the response field.
_SERIES_DIMENSIONS: dict[str, str] = {"model": "model", "user_id": "user", "api_key_id": "api_key", "source": "source"}

# A session that reports more contexts than this is no agent changing branch, so the rest are not kept.
MAX_TASK_CONTEXTS_PER_SESSION = 200

# How many of a branch's sessions one receipt lists.
_RECEIPT_SESSIONS = 200


def _utc_window(start_date: datetime | None, end_date: datetime | None) -> tuple[datetime, datetime]:
    # In UTC, not the caller's offset: SQLite compares a bound's wall-clock digits and drops the offset.
    start, end = resolve_window(start_date, end_date)
    return start.astimezone(UTC), end.astimezone(UTC)


class UsageService:
    """Usage rows, read inside a scope the caller derived.

    A breakdown by user or by key is labeled with the user's alias or the key's
    name, read through the domains that own them.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        usage_logs: UsageLogRepository,
        task_contexts: TaskContextRepository,
        *,
        rollup: UsageRollupRepository,
        keys: ApiKeyService,
        users: UserAccess,
    ) -> None:
        self._uow = uow
        self._usage_logs = usage_logs
        self._task_contexts = task_contexts
        self._rollup = rollup
        self._keys = keys
        self._users = users

    async def reassign_owner(self, user_ids: Collection[str], to_user_id: str) -> None:
        """Move these users' usage onto ``to_user_id``, clearing the caller-supplied fields that could name a person.

        Where their sessions were working goes too: a repository or branch name can name a person.
        """
        async with self._uow:
            # Before the rows move: a refresh pass that read them under the old owner
            # would write that owner's cells back, and the backfill would never revisit them.
            await self._rollup.lock()
            # The rows change hands, so the hours they sit in are built again after.
            hours = await self._usage_logs.hours_by_workspace(user_ids=user_ids)
            await self._usage_logs.reassign_owner(user_ids, to_user_id)
            await self._rollup.rebuild_hours(hours)
            await self._task_contexts.delete_for_users(user_ids)

    async def refresh_rollup(self, *, now: datetime, recent_hours: int, backfill_hours: int) -> None:
        """Rebuild the rollup's last ``recent_hours`` and the ``backfill_hours`` before what it covers.

        The recent hours are rebuilt every time, so a row no writer added to its cell
        (one written by a deployment that predates the rollup, say) is in it within
        a pass. Older history is filled a chunk per pass, newest first, and the
        coverage moves back with each chunk. Another worker holding the lock means
        this pass is already being done, so it is skipped.
        """
        async with self._uow:
            if not await self._rollup.try_lock():
                return
            current = int(now.timestamp()) // 3600
            recent = current - recent_hours
            await self._rollup.rebuild(recent, current + 1)
            covered = await self._rollup.covered_from()
            covered = recent if covered is None else min(covered, recent)
            oldest = await self._usage_logs.oldest_hour()
            if oldest is not None and oldest < covered:
                start = max(oldest, covered - backfill_hours)
                await self._rollup.rebuild(start, covered)
                covered = start
            await self._rollup.set_covered_from(covered)

    async def record_task_context(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: str | None,
        api_key_id: str,
        session_id: str,
        repo: str,
        branch: str,
        observed_at: datetime,
    ) -> bool:
        """Keep the repository and branch a session reports working in; False when nothing new was kept.

        The session is the caller's own: its trace id is derived from the key's
        workspace and user, as it is for the requests that session routes, so a
        report can never attach to another user's or another tenant's session.
        A report that repeats the context already in force is not kept, nor one
        observed in the future, which would claim usage not yet spent. A session's
        reports are read in the order they arrive, which is the order the hook's
        queue sends them in.
        """
        now = datetime.now(UTC)
        at = min(observed_at if observed_at.tzinfo else observed_at.replace(tzinfo=UTC), now)
        trace_id = SessionRef("harness", session_id).trace_id(workspace_id, user_id, api_key_id)
        async with self._uow:
            current = await self._task_contexts.latest_at(workspace_id, trace_id, at)
            if current is not None and (current.repo, current.branch) == (repo, branch):
                return False
            if await self._task_contexts.count_for_trace(workspace_id, trace_id) >= MAX_TASK_CONTEXTS_PER_SESSION:
                return False
            return await self._task_contexts.insert_absent(
                workspace_id=workspace_id, trace_id=trace_id, observed_at=at, user_id=user_id, repo=repo, branch=branch
            )

    async def receipts(
        self,
        scope: UsageScope,
        *,
        start_date: datetime | None,
        end_date: datetime | None,
        user_ids: list[str] | None,
        workspace_id: uuid.UUID | None,
        skip: int = 0,
        limit: int,
    ) -> ReceiptList:
        """What each branch cost in a bounded window, dearest first.

        Only usage this gateway served inside a session that reported where it
        was working is counted, so the receipts need not add up to the window's spend.
        """
        start, end = _utc_window(start_date, end_date)
        filters = UsageFilters(start_date=start, end_date=end, user_id=user_ids, workspace_id=workspace_id)
        async with self._uow:
            # One row past the page says whether another page follows.
            rows = await self._task_contexts.receipts(filters, scope, skip=skip, limit=limit + 1)
        return ReceiptList(
            items=[
                Receipt(
                    repo=row.repo,
                    branch=row.branch,
                    cost=float(quantize_cost(row.cost)),
                    tokens=row.tokens,
                    requests=row.requests,
                    sessions=row.sessions,
                    first_activity=utc_iso(row.first_activity),
                    last_activity=utc_iso(row.last_activity),
                )
                for row in rows[:limit]
            ],
            has_more=len(rows) > limit,
            start=utc_iso(start),
            end=utc_iso(end),
        )

    async def receipt_detail(
        self,
        scope: UsageScope,
        *,
        repo: str,
        branch: str,
        start_date: datetime | None,
        end_date: datetime | None,
        user_ids: list[str] | None,
        workspace_id: uuid.UUID | None,
    ) -> ReceiptDetail | None:
        """One branch's cost in a bounded window by model and by session, or None when nothing was spent on it."""
        start, end = _utc_window(start_date, end_date)
        filters = UsageFilters(start_date=start, end_date=end, user_id=user_ids, workspace_id=workspace_id)
        async with self._uow:
            # Read apart from the two lists: each is capped, and a total of a capped list is short.
            totals = await self._task_contexts.receipt_totals(filters, scope, repo=repo, branch=branch)
            if totals is None:
                return None
            cost, tokens, requests = totals
            models = await self._task_contexts.receipt_models(
                filters, scope, repo=repo, branch=branch, limit=_BREAKDOWN_TOP_N
            )
            sessions = await self._task_contexts.receipt_sessions(
                filters, scope, repo=repo, branch=branch, limit=_RECEIPT_SESSIONS
            )
            aliases = await self._users.aliases({row.user_id for row in sessions if row.user_id is not None})
        return ReceiptDetail(
            repo=repo,
            branch=branch,
            cost=float(quantize_cost(cost)),
            tokens=tokens,
            requests=requests,
            by_model=[
                ReceiptModel(model=model, cost=float(quantize_cost(spent)), tokens=billed, requests=count)
                for model, spent, billed, count in models
            ],
            sessions=[
                ReceiptSession(
                    trace_id=row.trace_id,
                    user_id=row.user_id,
                    user_alias=aliases.get(row.user_id) if row.user_id is not None else None,
                    cost=float(quantize_cost(row.cost)),
                    tokens=row.tokens,
                    requests=row.requests,
                    first_activity=utc_iso(row.first_activity),
                    last_activity=utc_iso(row.last_activity),
                )
                for row in sessions
            ],
        )

    async def expire_task_contexts(self, *, observed_before: datetime) -> int:
        """Delete the contexts of every session whose first one is older than ``observed_before``; returns how many."""
        async with self._uow:
            return await self._task_contexts.delete_expired_sessions(observed_before)

    async def served_traffic(self, *, workspace_ids: Collection[uuid.UUID], since: datetime) -> list[ServedTraffic]:
        """The requests served here since ``since`` in these workspaces, by name sent, offering reached and key."""
        async with self._uow:
            return await self._usage_logs.served_traffic(workspace_ids=workspace_ids, since=since)

    async def offering_speed(
        self, *, workspace_ids: Collection[uuid.UUID], offerings: Collection[tuple[str, str, str]]
    ) -> dict[str, OfferingSpeed]:
        """How fast each offering answered these workspaces' requests lately, keyed by selector.

        ``offerings`` holds ``(selector, instance, model id)``. An offering with too
        few measured requests is absent.
        """
        async with self._uow:
            samples = await self._usage_logs.speed_samples(
                workspace_ids=workspace_ids,
                offerings=offerings,
                since=datetime.now(UTC) - SPEED_WINDOW,
                per_offering=SPEED_SAMPLE_CAP,
            )
        return speed_by_selector(samples, offerings)

    async def page(self, filters: UsageFilters, scope: UsageScope, *, skip: int, limit: int) -> list[UsageEntry]:
        """The rows matching these filters inside this scope, most recent first, each labeled with its user and key.

        The labels are read for the whole page at once rather than per row, and
        rather than left to the client: naming a page of rows must not cost a round
        trip each, nor oblige a dashboard to hold every user and every key in memory
        to label 100 rows. A row whose owner was deleted still comes back, with a
        null label.
        """
        async with self._uow:
            rows = await self._usage_logs.page(filters, scope, skip=skip, limit=limit)
            aliases = await self._users.aliases({row.user_id for row in rows if row.user_id is not None})
            names = await self._keys.key_names(
                {row.api_key_id for row in rows if row.api_key_id is not None}, workspace_ids=None
            )
        return [
            UsageEntry.from_model(
                row,
                user_alias=aliases.get(row.user_id) if row.user_id is not None else None,
                api_key_name=names.get(row.api_key_id) if row.api_key_id is not None else None,
            )
            for row in rows
        ]

    async def count(self, filters: UsageFilters, scope: UsageScope, *, imported_only: bool = False) -> int:
        """How many rows match these filters inside this scope; with ``imported_only``, only imported rows."""
        async with self._uow:
            return await self._usage_logs.count_matching(filters, scope, imported_only=imported_only)

    async def search_lines(
        self, workspace_id: uuid.UUID, attempt_ids: Collection[str]
    ) -> dict[str, tuple[SearchChargeLine, ...]]:
        """The web search lines settled on each of these rows in ``workspace_id``, by row id, for its trace."""
        async with self._uow:
            breakdowns = await self._usage_logs.pricing_breakdowns(workspace_id, attempt_ids)
        return {row_id: lines for row_id, breakdown in breakdowns.items() if (lines := search_charge_lines(breakdown))}

    async def request_settlement(self, request_id: str, *, api_key_id: str | None) -> RequestSettlement | None:
        """What one request settled at, or ``None`` until the row that settles it is written.

        With ``api_key_id`` only that key's rows count, so another key's request
        reads the same as one that does not exist. Absorbed rows and a vision
        side-call alone mean the row that settles the request has not been written
        yet.
        """
        async with self._uow:
            rows = await self._usage_logs.request_rows(request_id, api_key_id=api_key_id)
        if rows.served == 0 and rows.errors == 0 and rows.incomplete == 0:
            return None
        cost_usd = f"{quantize_cost(rows.cost):.6f}" if rows.priced_rows and rows.cost is not None else None
        # Only where every priced row recorded its tool part: a partial sum would understate it.
        tool_cost_known = cost_usd is not None and rows.tool_costed_rows == rows.priced_rows
        return RequestSettlement(
            request_id=request_id,
            status="error" if rows.errors else "incomplete" if rows.incomplete else "success",
            cost_usd=cost_usd,
            tool_cost_usd=(
                f"{quantize_cost(rows.tool_cost):.6f}" if tool_cost_known and rows.tool_cost is not None else None
            ),
            prompt_tokens=rows.prompt_tokens,
            completion_tokens=rows.completion_tokens,
            total_tokens=rows.total_tokens,
            row_count=rows.row_count,
        )

    async def cost_and_requests(self, filters: UsageFilters, scope: UsageScope) -> tuple[float, int]:
        """The spend and the request count over the matching rows, counting requests as every summary does."""
        async with self._uow:
            return await self._usage_logs.cost_and_requests(filters, scope)

    async def summary(
        self,
        filters: UsageFilters,
        scope: UsageScope,
        *,
        bucket: Bucket,
        dimensions: list[SummaryDimension] | None,
        group_by_tag: str | None = None,
    ) -> UsageSummary:
        """Totals, the requested breakdowns and a zero-filled series over a bounded window.

        Each breakdown is its own ``GROUP BY`` pass, so ``dimensions`` names the
        ones to compute; ``None`` computes them all.
        """
        start, end = resolve_window(filters.start_date, filters.end_date)
        filters = replace(filters, start_date=start, end_date=end)
        # ``none`` is dropped rather than rejected: it exists only so a caller can send
        # an empty selection, and it never contributes a dimension of its own.
        requested = _ALL_SUMMARY_DIMENSIONS if dimensions is None else {d for d in dimensions if d != "none"}
        async with self._uow:
            # The totals and every requested breakdown come back from one read, so
            # a summary that names several dimensions scans the window once rather
            # than once per dimension (see UsageLogRepository.summary_aggregates).
            aggregates = await self._usage_logs.summary_aggregates(
                filters,
                scope,
                dimensions={name: cap for name, cap in _SUMMARY_DIMENSIONS.items() if name in requested},
            )
            totals = aggregates.totals
            breakdowns = {
                name: await self._labeled(aggregates.groups.get(name, []), totals, dimension=name)
                for name in _SUMMARY_DIMENSIONS
                if name in requested
            }
            # The failure taxonomy is a GROUP BY pass like the others, so it answers to the
            # same selector rather than being charged to every caller: the tiles and the
            # timeline ask for no dimensions at all. No window reaches the cap (HTTP has
            # far fewer codes), so unlike the cost breakdowns there is no fold row.
            errors_by_status_code = (
                [
                    UsageErrorCodeRow(status_code=code, error_class=error_class_for(code), requests=requests)
                    for code, requests in await self._usage_logs.errors_by_status_code(
                        filters, scope, limit=_BREAKDOWN_TOP_N
                    )
                ]
                if _ERROR_TAXONOMY_DIMENSION in requested
                else []
            )
            by_tool = await self._usage_logs.tool_usage(filters, scope) if _TOOL_DIMENSION in requested else []
            by_tag = (
                _with_fold(
                    await self._usage_logs.groups(filters, scope, tag_key=group_by_tag, limit=_BREAKDOWN_TOP_N),
                    totals,
                )
                if group_by_tag
                else []
            )
            points = await self._usage_logs.series(filters, scope, bucket=bucket)
        # Zero-fill empty buckets so the chart is time-linear (GROUP BY drops gaps).
        series = dense_series(start, end, bucket, {point.bucket_start: point for point in points})
        return UsageSummary(
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            bucket=bucket,
            totals=totals,
            by_model=breakdowns.get("model", []),
            by_user=breakdowns.get("user", []),
            by_api_key=breakdowns.get("api_key", []),
            by_source=breakdowns.get("source", []),
            by_source_label=breakdowns.get("source_label", []),
            by_endpoint=breakdowns.get("endpoint", []),
            by_provider=breakdowns.get("provider", []),
            by_tool=by_tool,
            by_tag=by_tag,
            errors_by_status_code=errors_by_status_code,
            series=series,
        )

    async def grouped_series(
        self, filters: UsageFilters, scope: UsageScope, *, bucket: Bucket, group_by: SeriesGroupBy
    ) -> UsageGroupedSeries:
        """A series split by one dimension: the window's top groups by spend, the rest folded into one.

        The points are sparse, so it is the bucket grid that is bounded: an hourly
        bucket over the widest window would otherwise be ~8.8k buckets for each group.
        """
        start, end = resolve_window(filters.start_date, filters.end_date)
        filters = replace(filters, start_date=start, end_date=end)
        step = timedelta(hours=1) if bucket == "hour" else timedelta(days=1)
        if (end - start) / step > MAX_SERIES_POINTS:
            raise UsageSeriesTooLongError(MAX_SERIES_POINTS, bucket)
        dimension = _SERIES_DIMENSIONS[group_by]
        async with self._uow:
            totals = await self._usage_logs.totals(filters, scope)
            groups = await self._breakdown(filters, scope, totals, dimension=dimension, limit=SERIES_TOP_N)
            points = await self._usage_logs.grouped_series(
                filters,
                scope,
                bucket=bucket,
                dimension=dimension,
                named={group.key for group in groups if group.key is not None},
                keeps_null=any(group.key is None and not group.is_other for group in groups),
            )
        return UsageGroupedSeries(
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            bucket=bucket,
            group_by=group_by,
            groups=groups,
            points=sorted(points, key=lambda point: point.bucket_start),
        )

    async def _breakdown(
        self, filters: UsageFilters, scope: UsageScope, totals: UsageTotals, *, dimension: str, limit: int
    ) -> list[UsageGroupRow]:
        """One dimension's top groups, read on its own and labeled.

        Used where the caller needs a single dimension rather than a whole
        summary (:meth:`grouped_series`); the summary itself reads every
        dimension it needs in one pass and labels those rows with :meth:`_labeled`.
        """
        rows = await self._usage_logs.groups(filters, scope, dimension=dimension, limit=limit)
        return await self._labeled(rows, totals, dimension=dimension)

    async def _labeled(self, rows: list[UsageGroupRow], totals: UsageTotals, *, dimension: str) -> list[UsageGroupRow]:
        """One dimension's top groups, labeled where the key is an opaque id, with the remainder folded.

        The user and key dimensions are labeled because their keys are ids:
        resolving the label here is what lets a client offer a user or key filter
        without holding those whole tables. A model is labeled and grouped with
        its other spellings (:func:`grouped_models`); a source or endpoint
        already reads as its own name.
        """
        if dimension == "model":
            return _with_fold(grouped_models(rows), totals)
        keys = {row.key for row in rows if row.key is not None}
        if dimension == "user":
            labels = await self._users.aliases(keys)
        elif dimension == "api_key":
            labels = await self._keys.key_names(keys, workspace_ids=None)
        else:
            labels = {}
        if labels:
            rows = [
                row.model_copy(update={"label": labels.get(row.key)}) if row.key is not None else row for row in rows
            ]
        return _with_fold(rows, totals)


def _with_fold(rows: list[UsageGroupRow], totals: UsageTotals) -> list[UsageGroupRow]:
    """Append the groups past the cap as one synthesized ``other`` row, so a breakdown reconciles with the totals."""
    # request_count is an exact integer, so a positive residual is the reliable
    # signal that groups were folded; cost/tokens residuals follow from totals.
    residual_requests = totals.request_count - sum(row.requests for row in rows)
    if residual_requests <= 0:
        return rows
    billed_total = totals.billed_input_tokens + totals.billed_output_tokens
    return [
        *rows,
        UsageGroupRow(
            key=None,
            cost=totals.cost - sum(row.cost for row in rows),
            tokens=billed_total - sum(row.tokens for row in rows),
            requests=residual_requests,
            is_other=True,
        ),
    ]
