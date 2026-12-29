"""Moving every vector store of a workspace to one embedding model: one run per store, started as a caller starts one.

Nothing records the move as a whole. How far it is, and what a second call still has to start, is read from the stores
and their runs, so a call that stops part way leaves nothing to repair.
"""

import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from gateway.core.database import DATABASE_ERRORS, database_refusal, describe_database_error
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.vector_stores_exceptions import (
    ReindexInProgressError,
    ReindexNotPausedError,
    ReindexUnnecessaryError,
    VectorStoreBeingRemovedError,
    VectorStoreNotFoundError,
)
from gateway.log_config import logger
from gateway.models.vector_stores import VectorStoreVisibility
from gateway.repositories.vector_stores import (
    MissingFiles,
    PageCut,
    PausedRun,
    SearchedModel,
    StandingStore,
    StoreMove,
    VectorStoreRepositories,
    WorkspaceMove,
)
from gateway.schemas.vector_stores import (
    EmbeddingSettings,
    ReindexRefusal,
    ReindexTarget,
    SearchAccess,
    StoreMoveSize,
    StoreStandings,
    VectorStoreReindexCreateRequest,
    VectorStoreReindexResumeRequest,
    WorkspaceReindexEstimate,
    WorkspaceReindexRefusal,
    WorkspaceReindexResume,
    WorkspaceReindexResumeStore,
    WorkspaceReindexStart,
    WorkspaceReindexStore,
)
from gateway.services.model_access import is_model_allowed
from gateway.services.vector_stores._ingestion import safe_text_limit
from gateway.services.vector_stores._reindex_service import (
    _ADMISSIONS,
    SEARCH_SCOPES,
    EmbeddingPrice,
    ModelRefusal,
    ReachedModel,
    ReindexPayments,
    WorkspaceKeys,
    _left_of,
    _payer,
    _refuse_removed,
    _require_embedding,
    _Work,
)
from gateway.services.vector_stores._reindexes import already_moving, resume_reindex, start_reindex
from gateway.services.vector_stores._service import (
    PageRequest,
    StoreCaller,
    could_be_an_id,
    reached_store,
    refusing_a_deleted_caller,
)

_ANSWERED_AT_MOST = 500
# Below the minute after which a proxy usually gives up on an answer. The stores left are for the next call.
_STARTING_SECONDS = 20.0
_RESUMED_AT_ONCE = 500
# A store that another change holds is left for the next call.
_LOCK_WAIT_MS = 1000
# Once this many made the call wait, the others get only a moment, so that they do not use up its time.
_WAITED_FOR = 3
_BRIEF_LOCK_WAIT_MS = 50
_LOCK_NOT_AVAILABLE = "55P03"
_BUSY = ModelRefusal("store_busy", "Something else is changing this store. Make the same call again.")
_NOT_WRITTEN = ModelRefusal(
    "server_error", "The database refused the change. If it does so again, the gateway's log says more."
)
_NOTHING = MissingFiles(0, 0, 0)
_FREE = EmbeddingPrice(Decimal(0))

_Standings = dict[StoreMove, dict[VectorStoreVisibility, int]]


class _MoreWorkError(Exception):
    """A store takes more than the budgets were asked for."""

    def __init__(self, work: _Work) -> None:
        super().__init__()
        self.work = work


def _lock_wait(refusals: Iterable[ModelRefusal]) -> int:
    waited = sum(why is _BUSY for why in refusals)
    return _LOCK_WAIT_MS if waited < _WAITED_FOR else _BRIEF_LOCK_WAIT_MS


@dataclass
class _Whole:
    """What a start was admitted for: the text of each store, and the price of it all."""

    model: str
    texts: dict[str, int]
    price: EmbeddingPrice

    def cost_of(self, store_id: str) -> Decimal | None:
        return _share(self.price, self.texts[store_id], sum(self.texts.values()))


class WorkspaceReindexes:
    def __init__(self, uow: UnitOfWork, repositories: VectorStoreRepositories, *, keys: WorkspaceKeys) -> None:
        self._uow = uow
        self._repos = repositories
        self._keys = keys

    async def estimate(
        self,
        caller: StoreCaller,
        target: ReindexTarget,
        page: PageRequest,
        payments: ReindexPayments,
        *,
        standing: str | None = None,
    ) -> WorkspaceReindexEstimate:
        move = _move(caller, target)
        async with self._uow:
            standings = await self._repos.reindexes.standings(move)
            moved = await self._repos.reindexes.models_moved(move)
            size = await self._repos.files.searchable_size_of_all(move.to_move())
            rows, has_more = await self._page(move, page, standing=standing)
            sizes = await self._repos.files.searchable_sizes(
                [row.store_id for row in rows if row.standing == StoreMove.TO_MOVE]
            )
        price = _FREE if _is_under_way(standings) else await payments.price(move.model, text_bytes=size.text_bytes)
        reached = await _reached(move, moved, payments)
        return WorkspaceReindexEstimate.of(
            target,
            counts=_counts_of(standings),
            files=size.count,
            chunks=size.chunks,
            text_bytes=size.text_bytes,
            cost=price.cost_usd,
            text_limit=safe_text_limit(_least_limit(reached)),
            search_access=await self._search_access(caller, move, moved, reached, payments),
            stores=[_shown(row, _estimate_of(row, sizes, size, price)) for row in rows],
            has_more=has_more,
        )

    async def start(
        self,
        caller: StoreCaller,
        request: VectorStoreReindexCreateRequest,
        payments: ReindexPayments,
        *,
        limit: int = PageRequest.DEFAULT_LIMIT,
    ) -> WorkspaceReindexStart:
        """Refused as a whole when what is left to move does not fit the caller's budgets, before any run starts."""
        _require_embedding(caller)
        move = _move(caller, request)
        ends = time.monotonic() + _STARTING_SECONDS
        async with self._uow:
            store_ids = await self._repos.reindexes.stores_to_move(move)
            before = await self._repos.reindexes.standings(move)
            moved = await self._repos.reindexes.models_moved(move)
            sizes = await self._repos.files.searchable_sizes(move.to_move())
        texts = {store_id: sizes.get(store_id, _NOTHING).text_bytes for store_id in store_ids}
        if texts:
            price = await payments.admit(move.model, text_bytes=sum(texts.values()))
        else:
            # A model the key may not use is refused all the same, unless stores are on it or moving to it.
            price = _FREE if _is_under_way(before) else await payments.price(move.model, text_bytes=0)
        reached = await _reached(move, moved, payments)
        access = await self._search_access(caller, move, moved, reached, payments)
        costs, refusals = await self._start_each(caller, request, texts, price, payments, ends=ends)
        async with self._uow:
            standings = await self._repos.reindexes.standings(move)
            rows, has_more = await self._page(move, PageRequest(limit=limit), standing=None)
        return WorkspaceReindexStart.of(
            request,
            started=len(costs),
            refusals=refusals,
            counts=_counts_of(standings),
            cost=_sum_of(costs),
            search_access=access,
            stores=[_shown(row, None) for row in rows],
            has_more=has_more,
        )

    async def resume(
        self, caller: StoreCaller, request: VectorStoreReindexResumeRequest, payments: ReindexPayments
    ) -> WorkspaceReindexResume:
        """Refused as a whole when what the paused runs still have to embed does not fit the caller's budgets, before
        any is resumed. A run to a model this key cannot use stays paused and does not count.
        """
        _require_embedding(caller)
        ends = time.monotonic() + _STARTING_SECONDS
        async with self._uow:
            # Read before the sizes, so what these runs embed is in them, and only these are resumed.
            paused = await self._repos.reindexes.paused(caller.audience)
            left = await self._repos.files.left_of_paused(
                caller.audience, skip_failed=request.skip_failed_files, retry_skipped=request.retry_skipped_files
            )
        checked = {
            run.id: _Work(run.model, left.get(run.id, 0), spends=run.id in left or not run.prepared) for run in paused
        }
        refused = await payments.admit_all(_texts_of(checked.values()))
        ready = [run for run in paused if run.model not in refused]
        checked = {run.id: checked[run.id] for run in ready}
        resumed, failed = await self._resume_each(caller, ready, checked, request, payments, ends=ends)
        async with self._uow:
            now_paused = await self._repos.reindexes.paused(caller.audience)
        done = {run.id for run in resumed}
        still = [run for run in now_paused if run.id not in done]
        reasons = {run.id: refused.get(run.model) or failed.get(run.id) for run in still}
        final = sum(reason is not None and reason is not _BUSY for reason in reasons.values())
        entries = [_resumed(run, None) for run in resumed] + [
            _resumed(run, reason) for run in still if (reason := reasons[run.id]) is not None
        ]
        return WorkspaceReindexResume(
            resumed=len(resumed), refused=final, left=len(still) - final, data=entries[:_ANSWERED_AT_MOST]
        )

    async def _resume_each(
        self,
        caller: StoreCaller,
        runs: list[PausedRun],
        checked: dict[str, _Work],
        request: VectorStoreReindexResumeRequest,
        payments: ReindexPayments,
        *,
        ends: float,
    ) -> tuple[list[PausedRun], dict[str, ModelRefusal]]:
        """Those resumed, and why each of the others that failed did. One at least is tried, whatever the time. Those
        that fail do not count towards how many one call resumes, so they do not keep the others from their turn.
        """
        resumed: list[PausedRun] = []
        failed: dict[str, ModelRefusal] = {}
        for nth, run in enumerate(runs):
            if len(resumed) == _RESUMED_AT_ONCE or (nth and time.monotonic() >= ends):
                break
            try:
                refusal = await self._resume_checked(
                    caller, run, checked, request, payments, lock_wait=_lock_wait(failed.values())
                )
            except (ReindexNotPausedError, VectorStoreBeingRemovedError, VectorStoreNotFoundError):
                # Somebody else resumed or cancelled it, or deleted its store, since it was listed.
                continue
            except DATABASE_ERRORS as exc:
                refusal = _failure(run.store_id, exc)
            if refusal is None:
                resumed.append(run)
            else:
                failed[run.id] = refusal
        return resumed, failed

    async def _resume_checked(
        self,
        caller: StoreCaller,
        run: PausedRun,
        checked: dict[str, _Work],
        request: VectorStoreReindexResumeRequest,
        payments: ReindexPayments,
        *,
        lock_wait: int,
    ) -> ModelRefusal | None:
        """Asks again for one that takes more than was checked, as the resume of a single one does."""
        for _asked in range(1, _ADMISSIONS):
            try:
                await self._resume_one(caller, run, checked[run.id], request, lock_wait=lock_wait)
            except _MoreWorkError as more:
                now = {**checked, run.id: more.work}
                answer = await payments.admit_again(more.work.model, _texts_of(now.values()))
                if isinstance(answer, ModelRefusal):
                    return answer
                checked[run.id] = more.work
            else:
                return None
        await self._resume_one(caller, run, None, request, lock_wait=lock_wait)
        return None

    async def _resume_one(
        self,
        caller: StoreCaller,
        paused: PausedRun,
        checked: _Work | None,
        request: VectorStoreReindexResumeRequest,
        *,
        lock_wait: int,
    ) -> None:
        with refusing_a_deleted_caller():
            async with self._uow:
                await self._repos.stores.limit_lock_waits(lock_wait)
                store = await reached_store(self._repos, caller, paused.store_id, lock=True)
                _refuse_removed(store)
                run = await self._repos.reindexes.locked(paused.id)
                if run is None:
                    raise VectorStoreNotFoundError
                work = await _left_of(self._repos, store, run, request)
                if checked is not None and work.exceeds(checked):
                    raise _MoreWorkError(work)
                await resume_reindex(
                    self._repos,
                    run,
                    payer=_payer(caller),
                    now=datetime.now(UTC),
                    skip_failed_files=request.skip_failed_files,
                    retry_skipped_files=request.retry_skipped_files,
                )

    async def _start_each(
        self,
        caller: StoreCaller,
        request: VectorStoreReindexCreateRequest,
        texts: dict[str, int],
        price: EmbeddingPrice,
        payments: ReindexPayments,
        *,
        ends: float,
    ) -> tuple[list[Decimal | None], list[WorkspaceReindexRefusal]]:
        """What each run started should cost, and the stores that failed. Each in a step of its own, so none waits on
        the locks of the others and those started stay started. One at least is tried, whatever the time.
        """
        whole = _Whole(request.embedding_model, texts, price)
        costs: list[Decimal | None] = []
        failed: dict[str, ModelRefusal] = {}
        for nth, store_id in enumerate(list(texts)):
            if nth and time.monotonic() >= ends:
                break
            try:
                refusal = await self._start_checked(
                    caller, store_id, request, whole, payments, lock_wait=_lock_wait(failed.values())
                )
            except (
                ReindexInProgressError,
                ReindexUnnecessaryError,
                VectorStoreBeingRemovedError,
                VectorStoreNotFoundError,
            ):
                # It changed since it was listed. The answer says how it stands now.
                continue
            except DATABASE_ERRORS as exc:
                refusal = _failure(store_id, exc)
            if refusal is None:
                costs.append(whole.cost_of(store_id))
            else:
                failed[store_id] = refusal
        # Those that pass come first, since they are what makes another call worth it.
        shown = sorted(failed.items(), key=lambda entry: entry[1] is not _BUSY)
        return costs, [
            WorkspaceReindexRefusal(vector_store_id=store_id, refusal=_refusal(why))
            for store_id, why in shown[:_ANSWERED_AT_MOST]
        ]

    async def _start_checked(
        self,
        caller: StoreCaller,
        store_id: str,
        request: VectorStoreReindexCreateRequest,
        whole: "_Whole",
        payments: ReindexPayments,
        *,
        lock_wait: int,
    ) -> ModelRefusal | None:
        """Asks again for one that has more text than was checked, as the start of a single one does."""
        for asked in range(1, _ADMISSIONS + 1):
            cost = whole.cost_of(store_id)
            checked = whole.texts[store_id] if asked < _ADMISSIONS else None
            try:
                await self._start_one(caller, store_id, request, checked=checked, cost=cost, lock_wait=lock_wait)
                break
            except _MoreWorkError as more:
                texts = {**whole.texts, store_id: more.work.text_bytes}
                answer = await payments.admit_again(whole.model, {whole.model: sum(texts.values())})
                if isinstance(answer, ModelRefusal):
                    return answer
                whole.texts, whole.price = texts, answer
        return None

    async def _start_one(
        self,
        caller: StoreCaller,
        store_id: str,
        request: VectorStoreReindexCreateRequest,
        *,
        checked: int | None,
        cost: Decimal | None,
        lock_wait: int,
    ) -> None:
        model, dimension = request.embedding_model, request.embedding_dimension
        with refusing_a_deleted_caller():
            async with self._uow:
                await self._repos.stores.limit_lock_waits(lock_wait)
                store = await reached_store(self._repos, caller, store_id, lock=True)
                _refuse_removed(store)
                active = await already_moving(self._repos, store, model=model, dimension=dimension)
                if active is not None:
                    raise ReindexInProgressError(active.id, active.to_embedding_model)
                size = (await self._repos.files.searchable_sizes([store_id])).get(store_id, _NOTHING)
                if checked is not None and size.text_bytes > checked:
                    raise _MoreWorkError(_Work(model, size.text_bytes, spends=True))
                await start_reindex(
                    self._repos,
                    store,
                    model=model,
                    dimension=dimension,
                    payer=_payer(caller),
                    skip_failed_files=request.skip_failed_files,
                    estimated_cost=cost,
                )

    async def _page(
        self, move: WorkspaceMove, page: PageRequest, *, standing: str | None
    ) -> tuple[list[StandingStore], bool]:
        cut = PageCut(
            limit=page.limit,
            ascending=page.order == "asc",
            after=await self._cursor(move, page.after),
            before=await self._cursor(move, page.before),
        )
        rows = await self._repos.reindexes.page_of_move(move, cut, standing=standing)
        has_more = len(rows) > page.limit
        rows = rows[: page.limit]
        if not cut.reads_forward:
            rows.reverse()
        return rows, has_more

    async def _cursor(self, move: WorkspaceMove, store_id: str | None) -> tuple[datetime, str] | None:
        if store_id is None:
            return None
        cursor = await self._repos.stores.cursor_of(store_id, move.audience) if could_be_an_id(store_id) else None
        if cursor is None:
            raise VectorStoreNotFoundError
        return cursor

    async def _search_access(
        self,
        caller: StoreCaller,
        move: WorkspaceMove,
        moved: list[SearchedModel],
        reached: dict[str, ReachedModel | None],
        payments: ReindexPayments,
    ) -> SearchAccess | None:
        """Of the keys that can search one of the stores to move or moving today."""
        named = reached.get(move.model)
        if named is None and any(one.becomes is None for one in moved):
            return None
        # What a search of each store embeds with today, None where that is not known, and after the move.
        searched: dict[VectorStoreVisibility, set[tuple[str | None, str]]] = {
            seen_by: set() for seen_by in VectorStoreVisibility
        }
        for one in moved:
            current = one.target
            if current is None and (found := await payments.reached(one.model)) is not None:
                current = found.target
            becomes = one.becomes or (None if named is None else named.target)
            if becomes is not None:
                searched[one.visibility].add((current, becomes))
        active = without = 0
        for key in await self._keys.models_of_keys_holding(caller.workspace_id, SEARCH_SCOPES) if moved else []:
            after = {
                becomes
                for seen_by, targets in searched.items()
                # The only private stores a caller reaches are their own user's.
                if seen_by == VectorStoreVisibility.WORKSPACE or key.user_id == caller.user_id
                for current, becomes in targets
                if current is None or is_model_allowed(key.allowed_models, current)
            }
            active += bool(after)
            without += not all(is_model_allowed(key.allowed_models, becomes) for becomes in after)
        return SearchAccess(active_keys=active, keys_without_model=without)


def _move(caller: StoreCaller, target: ReindexTarget) -> WorkspaceMove:
    return WorkspaceMove(caller.audience, target.embedding_model, target.embedding_dimension)


def _is_under_way(standings: _Standings) -> bool:
    """Nothing is left to start, and stores are moving to the model or on it. How they stand is then all there is to
    say: the name may reach another model by now, or none.
    """
    counts = {standing: sum(by_visibility.values()) for standing, by_visibility in standings.items()}
    return counts[StoreMove.TO_MOVE] == 0 and counts[StoreMove.MOVING] + counts[StoreMove.ON_MODEL] > 0


async def _reached(
    move: WorkspaceMove, moved: list[SearchedModel], payments: ReindexPayments
) -> dict[str, ReachedModel | None]:
    """Every model the new indexes are made with, or will be."""
    names = sorted({one.becomes or move.model for one in moved} or {move.model})
    return {name: await payments.reached(name) for name in names}


def _least_limit(reached: dict[str, ReachedModel | None]) -> int | None:
    limits = [None if one is None else one.text_limit for one in reached.values()]
    known = [limit for limit in limits if limit is not None]
    return min(known) if len(known) == len(limits) else None


def _texts_of(works: Iterable[_Work]) -> dict[str, int | None]:
    """All there is to embed with each model, None where that is nothing."""
    works = list(works)
    texts: dict[str, int | None] = dict.fromkeys(sorted({work.model for work in works}))
    for work in works:
        if work.spends:
            texts[work.model] = (texts[work.model] or 0) + work.text_bytes
    return texts


def _sum_of(costs: list[Decimal | None]) -> Decimal | None:
    known = [cost for cost in costs if cost is not None]
    return sum(known, Decimal(0)) if known and len(known) == len(costs) else None


def _failure(store_id: str, exc: BaseException) -> ModelRefusal:
    logger.warning("Could not re-index vector store %s: %s", store_id, describe_database_error(exc))
    code, _constraint = database_refusal(exc)
    return _BUSY if code == _LOCK_NOT_AVAILABLE else _NOT_WRITTEN


def _refusal(why: ModelRefusal) -> ReindexRefusal:
    return ReindexRefusal(code=why.code, message=why.message)


def _resumed(run: PausedRun, why: ModelRefusal | None) -> WorkspaceReindexResumeStore:
    return WorkspaceReindexResumeStore(
        vector_store_id=run.store_id,
        reindex_id=run.id,
        resumed=why is None,
        refusal=None if why is None else _refusal(why),
    )


def _share(price: EmbeddingPrice, text_bytes: int, whole: int) -> Decimal | None:
    """What part of the whole price is for this much of the text."""
    if price.cost_usd is None or whole == 0:
        return price.cost_usd
    return price.cost_usd * text_bytes / whole


def _estimate_of(
    row: StandingStore, sizes: dict[str, MissingFiles], whole: MissingFiles, price: EmbeddingPrice
) -> StoreMoveSize | None:
    if row.standing != StoreMove.TO_MOVE:
        return None
    size = sizes.get(row.store_id, _NOTHING)
    return StoreMoveSize.of(
        files=size.count, text_bytes=size.text_bytes, cost=_share(price, size.text_bytes, whole.text_bytes)
    )


def _shown(row: StandingStore, estimate: StoreMoveSize | None) -> WorkspaceReindexStore:
    return WorkspaceReindexStore.of(
        store_id=row.store_id,
        name=row.name,
        standing=row.standing.value,
        uses=EmbeddingSettings(embedding_model=row.embedding_model, embedding_dimension=row.embedding_dimension),
        reindex=row.reindex,
        estimate=estimate,
    )


def _counts_of(standings: _Standings) -> StoreStandings:
    counts = {standing: sum(by_visibility.values()) for standing, by_visibility in standings.items()}
    return StoreStandings(
        to_move=counts[StoreMove.TO_MOVE],
        moving=counts[StoreMove.MOVING],
        moving_elsewhere=counts[StoreMove.MOVING_ELSEWHERE],
        on_model=counts[StoreMove.ON_MODEL],
        total=sum(counts.values()),
    )
