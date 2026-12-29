import uuid
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal

from gateway.core.metered_pricing import quantize_cost
from gateway.core.sql import WorkspaceIds, utc_iso
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.usage_and_telemetry_exceptions import UsageSeriesTooLongError
from gateway.repositories.usage_and_telemetry import (
    CELL_DIMENSIONS,
    FOLD_GROUP_CAP,
    HOUR_S,
    CellWindow,
    Coverage,
    MemoryProviderCallRepository,
    ReceiptRow,
    ServedTraffic,
    TaskBudgetRepository,
    TaskContextRepository,
    UsageFilters,
    UsageLogRepository,
    UsageRollupRepository,
    UsageScope,
    hour_of,
    reads_cells,
)
from gateway.schemas.usage_and_telemetry import (
    Bucket,
    MemoryProviderUsage,
    Receipt,
    ReceiptDetail,
    ReceiptList,
    ReceiptModel,
    ReceiptSession,
    RequestSettlement,
    SeriesGroupBy,
    SummaryDimension,
    TaskBudget,
    TaskBudgetState,
    UsageEntry,
    UsageErrorCodeRow,
    UsageGroupedSeries,
    UsageGroupRow,
    UsageSeriesPoint,
    UsageSummary,
    UsageTotals,
    read_routing_plan,
)
from gateway.services.api_keys import ApiKeyService
from gateway.services.organizations import UserAccess
from gateway.services.pricing import routing_outcome
from gateway.services.traces import SessionRef
from gateway.services.usage_and_telemetry._memory_provider_usage import provider_usage_report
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

_BREAKDOWN_TOP_N = 100

# Sessions are far higher-cardinality than models or users, so they get a deeper cap to keep the
# head out of the other fold.
_SESSION_BREAKDOWN_TOP_N = 250

_SUMMARY_DIMENSIONS: dict[str, int] = {
    "model": _BREAKDOWN_TOP_N,
    "user": _BREAKDOWN_TOP_N,
    "api_key": _BREAKDOWN_TOP_N,
    "source": _BREAKDOWN_TOP_N,
    "source_label": _SESSION_BREAKDOWN_TOP_N,
    "endpoint": _BREAKDOWN_TOP_N,
    "provider": _BREAKDOWN_TOP_N,
}

# The failure taxonomy is the one dimension whose response field is not ``by_<name>``.
_ERROR_TAXONOMY_DIMENSION = "status_code"
_TOOL_DIMENSION = "tool"
_ALL_SUMMARY_DIMENSIONS: set[str] = set(_SUMMARY_DIMENSIONS) | {_ERROR_TAXONOMY_DIMENSION, _TOOL_DIMENSION}

_SERIES_DIMENSIONS: dict[str, str] = {"model": "model", "user_id": "user", "api_key_id": "api_key", "source": "source"}

MAX_TASK_CONTEXTS_PER_SESSION = 200

_RECEIPT_SESSIONS = 200

# A history budget is what this share of the user's other branches in the repository cost at most.
_HISTORY_QUANTILE = Decimal("0.75")
# Fewer branches than this say too little about what a task costs.
_HISTORY_MIN_TASKS = 5
# How many of a user's branches a budget read adds up.
_HISTORY_MAX_TASKS = 500
_CENT = Decimal("0.01")


def _history_budget(costs: Iterable[Decimal]) -> tuple[Decimal | None, int]:
    """The budget past branches suggest, rounded up to the cent, and how many branches that is read from."""
    paid = sorted(cost for cost in costs if cost > 0)
    if len(paid) < _HISTORY_MIN_TASKS:
        return None, len(paid)
    rank = int((_HISTORY_QUANTILE * len(paid)).to_integral_value(rounding=ROUND_CEILING))
    return paid[rank - 1].quantize(_CENT, rounding=ROUND_CEILING), len(paid)


def _task_budget(rows: Iterable[ReceiptRow], branch: str, limit: Decimal | None) -> TaskBudget:
    """One branch's budget, from the costs of its repository's branches and the limit its user set."""
    spent = Decimal(0)
    others: list[Decimal] = []
    for row in rows:
        if row.branch == branch:
            spent = row.cost
        else:
            others.append(row.cost)
    suggested, tasks = _history_budget(others)
    in_force = limit if limit is not None else suggested
    return TaskBudget(
        spent_usd=float(quantize_cost(spent)),
        limit_usd=None if in_force is None else float(in_force),
        source="set" if limit is not None else "history" if suggested is not None else None,
        suggested_usd=None if suggested is None else float(suggested),
        history_tasks=tasks,
    )


@dataclass(frozen=True)
class _SummaryParts:
    """A summary's reads before labeling: the breakdowns capped, the series sparse."""

    totals: UsageTotals
    groups: Mapping[str, list[UsageGroupRow]]
    errors_by_status_code: list[tuple[int | None, int]]
    points: list[UsageSeriesPoint]
    labels: Mapping[str, Mapping[str, str | None]] = field(default_factory=dict)


def _utc_window(start_date: datetime | None, end_date: datetime | None) -> tuple[datetime, datetime]:
    # In UTC, not the caller's offset: SQLite compares a bound's wall-clock digits and drops the offset.
    start, end = resolve_window(start_date, end_date)
    return start.astimezone(UTC), end.astimezone(UTC)


class UsageService:
    def __init__(
        self,
        uow: UnitOfWork,
        usage_logs: UsageLogRepository,
        task_contexts: TaskContextRepository,
        task_budgets: TaskBudgetRepository,
        *,
        rollup: UsageRollupRepository,
        keys: ApiKeyService,
        users: UserAccess,
        memory_provider_calls: MemoryProviderCallRepository,
    ) -> None:
        self._uow = uow
        self._usage_logs = usage_logs
        self._task_contexts = task_contexts
        self._task_budgets = task_budgets
        self._rollup = rollup
        self._keys = keys
        self._users = users
        self._memory_provider_calls = memory_provider_calls

    async def reassign_owner(self, user_ids: Collection[str], to_user_id: str) -> None:
        """Task contexts and the budgets set on them go too, since a repository or branch name can name a person."""
        async with self._uow:
            # Before the rows move: a refresh pass that read them under the old owner
            # would write that owner's cells back, and the backfill would never revisit them.
            await self._rollup.lock()
            # The rows change hands, so the hours they sit in are built again after.
            hours = await self._usage_logs.hours_by_workspace(user_ids=user_ids)
            await self._usage_logs.reassign_owner(user_ids, to_user_id)
            await self._rollup.rebuild_hours(hours)
            await self._task_contexts.delete_for_users(user_ids)
            await self._task_budgets.delete_for_users(user_ids)

    async def refresh_rollup(self, *, now: datetime, settle: timedelta, recent_hours: int, backfill_hours: int) -> bool:
        """Build the hours closed at least ``settle`` ago, and the ``backfill_hours`` before what the rollup covers.

        The last ``recent_hours`` of them are built again every pass, so a row that
        lands in an hour after it was built is in its cell within a pass. Older
        history is filled a chunk per pass, newest first, and the coverage moves back
        with each chunk. Returns False when another worker holds the lock and the
        pass is skipped.
        """
        async with self._uow:
            if not await self._rollup.try_lock():
                return False
            through = hour_of(now - settle)
            coverage = await self._rollup.coverage()
            recent = through - recent_hours
            # Back to where the last pass stopped, should the worker have been down for longer.
            start = recent if coverage is None else min(recent, coverage.through_hour)
            await self._rollup.rebuild(start, through)
            covered = start if coverage is None else min(coverage.from_hour, start)
            oldest = await self._usage_logs.oldest_hour()
            if oldest is not None and oldest < covered:
                first = max(oldest, covered - backfill_hours)
                await self._rollup.rebuild(first, covered)
                covered = first
            await self._rollup.set_coverage(Coverage(covered, through))
            return True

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
        """The trace id derives from the key's workspace and user, so a report cannot attach to
        another user's or tenant's session.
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
        budget_user_id: str | None = None,
        budget_window: timedelta | None = None,
    ) -> ReceiptList:
        """Only usage inside a session that reported where it worked is counted, so receipts need
        not add up to the window's spend. With ``budget_user_id``, each branch that user worked on
        or set a budget for also carries their budget. Its spend is theirs alone, read
        ``budget_window`` back and not over the window, so it need not match the row's cost.
        """
        start, end = _utc_window(start_date, end_date)
        filters = UsageFilters(start_date=start, end_date=end, user_id=user_ids, workspace_id=workspace_id)
        by_repo: dict[str, list[ReceiptRow]] = {}
        limits: dict[tuple[str, str], Decimal] = {}
        async with self._uow:
            rows = await self._task_contexts.receipts(filters, scope, skip=skip, limit=limit + 1)
            if budget_user_id is not None and budget_window is not None and rows:
                now = datetime.now(UTC)
                own = replace(filters, start_date=now - budget_window, end_date=now, user_id=[budget_user_id])
                for row in await self._task_contexts.receipts(own, scope, limit=_HISTORY_MAX_TASKS):
                    by_repo.setdefault(row.repo, []).append(row)
                limits = await self._task_budgets.limits_of(scope.workspaces, budget_user_id)
        # A branch is the user's to budget when they spent on it or already set its budget.
        theirs = {(row.repo, row.branch) for repo_rows in by_repo.values() for row in repo_rows} | set(limits)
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
                    budget=_task_budget(by_repo.get(row.repo, ()), row.branch, limits.get((row.repo, row.branch)))
                    if (row.repo, row.branch) in theirs
                    else None,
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
        start, end = _utc_window(start_date, end_date)
        filters = UsageFilters(start_date=start, end_date=end, user_id=user_ids, workspace_id=workspace_id)
        async with self._uow:
            # Totals are read apart from the two lists because each is capped and a total of a
            # capped list is short.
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

    async def task_budget(
        self, *, workspace_id: uuid.UUID, user_id: str, repo: str, branch: str, window: timedelta
    ) -> TaskBudgetState:
        """What this user means to spend on a branch and has spent on it, with usage read ``window`` back."""
        async with self._uow:
            return await self._task_budget_state(workspace_id, user_id, repo, branch, window)

    async def set_task_budget(
        self,
        *,
        workspace_id: uuid.UUID,
        user_id: str,
        repo: str,
        branch: str,
        limit_usd: float | None,
        window: timedelta,
    ) -> TaskBudgetState:
        """Set this user's budget for a branch, or with None remove it; returns the budget then in force."""
        async with self._uow:
            await self._put_task_budget(workspace_id, user_id, repo, branch, limit_usd)
            return await self._task_budget_state(workspace_id, user_id, repo, branch, window)

    async def set_own_task_budget(
        self, scope: UsageScope, *, user_id: str, repo: str, branch: str, limit_usd: float | None, window: timedelta
    ) -> TaskBudgetState | None:
        """Set a budget in the workspace this user last reported the branch in; None when they reported it in none.

        A person signed in to the dashboard names no workspace, and an agent reads
        the budget of the workspace its key belongs to.
        """
        async with self._uow:
            workspace_id = await self._task_contexts.latest_workspace(scope.workspaces, user_id, repo, branch)
            if workspace_id is None:
                return None
            if limit_usd is None:
                # The receipt list shows the budget set last in any workspace of the scope, so clear them all.
                await self._task_budgets.remove_in(scope.workspaces, user_id, repo, branch)
            else:
                await self._put_task_budget(workspace_id, user_id, repo, branch, limit_usd)
            return await self._task_budget_state(workspace_id, user_id, repo, branch, window)

    async def _put_task_budget(
        self, workspace_id: uuid.UUID, user_id: str, repo: str, branch: str, limit_usd: float | None
    ) -> None:
        if limit_usd is None:
            await self._task_budgets.remove(workspace_id, user_id, repo, branch)
        else:
            await self._task_budgets.put(workspace_id, user_id, repo, branch, Decimal(str(limit_usd)))

    async def _task_budget_state(
        self, workspace_id: uuid.UUID, user_id: str, repo: str, branch: str, window: timedelta
    ) -> TaskBudgetState:
        now = datetime.now(UTC)
        filters = UsageFilters(start_date=now - window, end_date=now, user_id=[user_id])
        scope = UsageScope(workspaces={workspace_id})
        rows = await self._task_contexts.receipts(filters, scope, repo=repo, limit=_HISTORY_MAX_TASKS)
        # The branch's own spend is read apart: the capped list drops a cheap branch of a busy repository.
        totals = await self._task_contexts.receipt_totals(filters, scope, repo=repo, branch=branch)
        limit = await self._task_budgets.limit(workspace_id, user_id, repo, branch)
        state = _task_budget(rows, branch, limit)
        if totals is not None:
            state = state.model_copy(update={"spent_usd": float(quantize_cost(totals[0]))})
        return TaskBudgetState(repo=repo, branch=branch, **state.model_dump())

    async def expire_task_contexts(self, *, observed_before: datetime) -> int:
        async with self._uow:
            await self._task_budgets.delete_set_before(observed_before)
            return await self._task_contexts.delete_expired_sessions(observed_before)

    async def served_traffic(self, *, scope: UsageScope, since: datetime) -> list[ServedTraffic]:
        async with self._uow:
            return await self._usage_logs.served_traffic(scope=scope, since=since)

    async def offering_speed(
        self, *, workspace_ids: Collection[uuid.UUID], offerings: Collection[tuple[str, str, str]]
    ) -> dict[str, OfferingSpeed]:
        async with self._uow:
            samples = await self._usage_logs.speed_samples(
                workspace_ids=workspace_ids,
                offerings=offerings,
                since=datetime.now(UTC) - SPEED_WINDOW,
                per_offering=SPEED_SAMPLE_CAP,
            )
        return speed_by_selector(samples, offerings)

    async def page(self, filters: UsageFilters, scope: UsageScope, *, skip: int, limit: int) -> list[UsageEntry]:
        """Labels are read for the whole page at once, and a row whose owner was deleted still comes
        back with a null label.
        """
        async with self._uow:
            rows = await self._usage_logs.page(filters, scope, skip=skip, limit=limit)
            aliases = await self._users.aliases({row.user_id for row in rows if row.user_id is not None})
            names = await self._keys.key_names(
                {row.api_key_id for row in rows if row.api_key_id is not None}, workspace_ids=None
            )
        entries = []
        for row in rows:
            plan = read_routing_plan(row.routing_plan)
            entries.append(
                UsageEntry.from_model(
                    row,
                    plan=plan,
                    outcome=routing_outcome(row, plan),
                    user_alias=aliases.get(row.user_id) if row.user_id is not None else None,
                    api_key_name=names.get(row.api_key_id) if row.api_key_id is not None else None,
                )
            )
        return entries

    async def count(self, filters: UsageFilters, scope: UsageScope, *, imported_only: bool = False) -> int:
        async with self._uow:
            return await self._usage_logs.count_matching(filters, scope, imported_only=imported_only)

    async def search_lines(
        self, workspace_id: uuid.UUID, attempt_ids: Collection[str]
    ) -> dict[str, tuple[SearchChargeLine, ...]]:
        async with self._uow:
            breakdowns = await self._usage_logs.pricing_breakdowns(workspace_id, attempt_ids)
        return {row_id: lines for row_id, breakdown in breakdowns.items() if (lines := search_charge_lines(breakdown))}

    async def request_settlement(self, request_id: str, *, api_key_id: str | None) -> RequestSettlement | None:
        """With ``api_key_id`` only that key's rows count, so another key's request reads the same
        as one that does not exist.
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

    async def memory_providers(
        self, workspaces: WorkspaceIds, *, start_date: datetime | None, end_date: datetime | None
    ) -> MemoryProviderUsage:
        """What memory providers Otari does not run were asked in these workspaces, in a bounded window."""
        start, end = resolve_window(start_date, end_date)
        async with self._uow:
            groups = await self._memory_provider_calls.groups(workspaces, since=start, until=end)
        return provider_usage_report(groups, start=start, end=end)

    async def cost_and_requests(self, filters: UsageFilters, scope: UsageScope) -> tuple[float, int]:
        async with self._uow:
            return await self._usage_logs.cost_and_requests(filters, scope)

    async def summary(
        self,
        filters: UsageFilters,
        scope: UsageScope,
        *,
        bucket: Bucket,
        dimensions: list[SummaryDimension] | None,
        include_series: bool = True,
        group_by_tag: str | None = None,
    ) -> UsageSummary:
        start, end = _utc_window(filters.start_date, filters.end_date)
        filters = replace(filters, start_date=start, end_date=end)
        requested = _ALL_SUMMARY_DIMENSIONS if dimensions is None else {d for d in dimensions if d != "none"}
        caps = {name: cap for name, cap in _SUMMARY_DIMENSIONS.items() if name in requested}
        with_errors = _ERROR_TAXONOMY_DIMENSION in requested
        async with self._uow:
            window = await self._cell_window(filters, scope, caps)
            if window is not None:
                parts = await self._parts_from_cells(
                    window, caps, bucket=bucket, with_errors=with_errors, with_series=include_series
                )
            else:
                parts = await self._parts_from_rows(
                    filters, scope, caps, bucket=bucket, with_errors=with_errors, with_series=include_series
                )
            totals = parts.totals
            breakdowns = {
                name: await self._labeled(
                    parts.groups.get(name, []), totals, dimension=name, labels=parts.labels.get(name)
                )
                for name in caps
            }
            # No window reaches the status code cap, so unlike the cost breakdowns there is no fold
            # row.
            errors_by_status_code = [
                UsageErrorCodeRow(status_code=code, error_class=error_class_for(code), requests=requests)
                for code, requests in parts.errors_by_status_code
            ]
            by_tool = await self._usage_logs.tool_usage(filters, scope) if _TOOL_DIMENSION in requested else []
            by_tag = (
                _with_fold(
                    await self._usage_logs.groups(filters, scope, tag_key=group_by_tag, limit=_BREAKDOWN_TOP_N),
                    totals,
                )
                if group_by_tag
                else []
            )
        series = (
            dense_series(start, end, bucket, {point.bucket_start: point for point in parts.points})
            if include_series
            else []
        )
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

    async def _parts_from_rows(
        self,
        filters: UsageFilters,
        scope: UsageScope,
        caps: Mapping[str, int],
        *,
        bucket: Bucket,
        with_errors: bool,
        with_series: bool,
    ) -> _SummaryParts:
        # The totals and every requested breakdown come back from one read (see
        # UsageLogRepository.summary_aggregates).
        aggregates = await self._usage_logs.summary_aggregates(filters, scope, dimensions=caps)
        return _SummaryParts(
            totals=aggregates.totals,
            groups=aggregates.groups,
            errors_by_status_code=(
                await self._usage_logs.errors_by_status_code(filters, scope, limit=_BREAKDOWN_TOP_N)
                if with_errors
                else []
            ),
            points=await self._usage_logs.series(filters, scope, bucket=bucket) if with_series else [],
        )

    async def _parts_from_cells(
        self, window: CellWindow, caps: Mapping[str, int], *, bucket: Bucket, with_errors: bool, with_series: bool
    ) -> _SummaryParts:
        aggregates = await self._rollup.summary_aggregates(window, dimensions=caps)
        groups: dict[str, list[UsageGroupRow]] = {}
        labels: dict[str, dict[str, str | None]] = {}
        for name, cap in caps.items():
            rows = aggregates.groups.get(name, [])
            if name in ("user", "api_key"):
                if len(rows) > FOLD_GROUP_CAP:
                    groups[name] = await self._usage_logs.groups(
                        window.filters, window.scope, dimension=name, limit=cap
                    )
                    continue
                rows, labels[name] = await self._gone_as_none(rows, dimension=name)
            groups[name] = rows[:cap]
        return _SummaryParts(
            totals=aggregates.totals,
            groups=groups,
            errors_by_status_code=(
                await self._rollup.errors_by_status_code(window, limit=_BREAKDOWN_TOP_N) if with_errors else []
            ),
            points=await self._rollup.series(window, bucket=bucket) if with_series else [],
            labels=labels,
        )

    async def _cell_window(
        self, filters: UsageFilters, scope: UsageScope, caps: Mapping[str, int]
    ) -> CellWindow | None:
        """The window as cells, or None where the rollup cannot answer it as the usage log would.

        The rollup keeps a user's or key's id after it is deleted, where the usage
        log's rows lose it, so a filter or scope naming one that is gone reads the rows.
        """
        start, end = filters.start_date, filters.end_date
        if start is None or end is None or not reads_cells(filters) or not caps.keys() <= CELL_DIMENSIONS.keys():
            return None
        coverage = await self._rollup.coverage()
        start_hour = hour_of(start)
        first_hour = start_hour if start == datetime.fromtimestamp(start_hour * HOUR_S, UTC) else start_hour + 1
        end_hour = hour_of(end)
        # The hours the rollup has not built yet are summed from the rows, as the partial hours are.
        last_hour = min(end_hour, coverage.through_hour if coverage else 0)
        # Uncovered hours past now hold no rows, so only elapsed uncovered hours count as lag.
        uncovered_tail = max(0, min(end_hour, hour_of(datetime.now(UTC))) - last_hour)
        if (
            coverage is None
            or coverage.from_hour > first_hour
            or first_hour >= last_hour
            or (last_hour - first_hour) < uncovered_tail
        ):
            return None
        users = [*(filters.user_id or []), *([scope.reader_id] if scope.reader_id is not None else [])]
        keys = [*(filters.api_key_id or []), *([scope.api_key_id] if scope.api_key_id is not None else [])]
        for ids, dimension in ((users, "user"), (keys, "api_key")):
            if ids and not set(ids) <= (await self._labels_of(set(ids), dimension=dimension)).keys():
                return None
        return CellWindow(
            filters=filters, scope=scope, start=start, end=end, first_hour=first_hour, last_hour=last_hour
        )

    async def _labels_of(self, ids: set[str], *, dimension: str) -> dict[str, str | None]:
        if dimension == "user":
            return await self._users.aliases(ids)
        return await self._keys.key_names(ids, workspace_ids=None)

    async def _gone_as_none(
        self, rows: list[UsageGroupRow], *, dimension: str
    ) -> tuple[list[UsageGroupRow], dict[str, str | None]]:
        """Fold the groups of deleted users or keys into the group with none, as their usage rows were."""
        labels = await self._labels_of({row.key for row in rows if row.key is not None}, dimension=dimension)
        if all(row.key is None or row.key in labels for row in rows):
            return rows, labels
        kept = [row for row in rows if row.key in labels]
        nobody = [row for row in rows if row.key not in labels]
        folded = UsageGroupRow(
            key=None,
            # Summed as decimals, as the usage log sums them, so the fold carries no float error.
            cost=float(sum((Decimal(str(row.cost)) for row in nobody), Decimal(0))),
            tokens=sum(row.tokens for row in nobody),
            requests=sum(row.requests for row in nobody),
        )
        return sorted([*kept, folded], key=lambda row: row.cost, reverse=True), labels

    async def grouped_series(
        self, filters: UsageFilters, scope: UsageScope, *, bucket: Bucket, group_by: SeriesGroupBy
    ) -> UsageGroupedSeries:
        """Points are sparse, so the bucket grid is what is bounded; an hourly bucket over the
        widest window would be about 8.8k per group.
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
        rows = await self._usage_logs.groups(filters, scope, dimension=dimension, limit=limit)
        return await self._labeled(rows, totals, dimension=dimension)

    async def _labeled(
        self,
        rows: list[UsageGroupRow],
        totals: UsageTotals,
        *,
        dimension: str,
        labels: Mapping[str, str | None] | None = None,
    ) -> list[UsageGroupRow]:
        if dimension == "model":
            return _with_fold(grouped_models(rows), totals)
        if labels is None:
            keys = {row.key for row in rows if row.key is not None}
            labels = await self._labels_of(keys, dimension=dimension) if dimension in ("user", "api_key") else {}
        if labels:
            rows = [
                row.model_copy(update={"label": labels.get(row.key)}) if row.key is not None else row for row in rows
            ]
        return _with_fold(rows, totals)


def _with_fold(rows: list[UsageGroupRow], totals: UsageTotals) -> list[UsageGroupRow]:
    # request_count is an exact integer, so a positive residual reliably signals folded groups.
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
