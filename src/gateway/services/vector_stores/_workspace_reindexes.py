"""Moving every vector store of a workspace to one embedding model: one run per store, started as a caller starts one.

Nothing records the move as a whole. How far it is, and what a second call still has to start, is read from the stores
and their runs, so a call that stops part way leaves nothing to repair.
"""

import itertools
import time
from collections.abc import Iterable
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
_GREW = ModelRefusal("store_changed", "This store has more to embed than was checked. Make the same call again.")
_NOT_WRITTEN = ModelRefusal(
    "server_error", "The database refused the change. If it does so again, the gateway's log says more."
)
# What another call can mend.
_PASSING = (_BUSY, _GREW)
_NOTHING = MissingFiles(0, 0, 0)

_Standings = dict[StoreMove, dict[VectorStoreVisibility, int]]


class _StoreGrewError(Exception):
    """A store has more to embed than the budgets were asked for."""


def _lock_wait(refusals: Iterable[ModelRefusal]) -> int:
    waited = sum(why is _BUSY for why in refusals)
    return _LOCK_WAIT_MS if waited < _WAITED_FOR else _BRIEF_LOCK_WAIT_MS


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
        model = _model_of(move, moved)
        price = await payments.price(model, text_bytes=size.text_bytes)
        reached = await payments.reached(model)
        return WorkspaceReindexEstimate.of(
            target,
            counts=_counts_of(standings),
            files=size.count,
            chunks=size.chunks,
            text_bytes=size.text_bytes,
            cost=price.cost_usd,
            text_limit=None if reached is None else safe_text_limit(reached.text_limit),
            search_access=await self._search_access(caller, moved, reached, payments),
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
            moved = await self._repos.reindexes.models_moved(move)
            sizes = await self._repos.files.searchable_sizes(move.to_move())
        texts = {store_id: sizes.get(store_id, _NOTHING).text_bytes for store_id in store_ids}
        whole = sum(texts.values())
        # With nothing to start, a model the key may not use is refused all the same.
        model = _model_of(move, moved)
        price = await (payments.admit if texts else payments.price)(model, text_bytes=whole)
        # Asked before any start: a store that refuses rolls its step back, and the calling key's row is then no
        # longer loaded.
        reached = await payments.reached(model)
        access = await self._search_access(caller, moved, reached, payments)
        started, refusals = await self._start_each(caller, request, texts, price, ends=ends)
        async with self._uow:
            standings = await self._repos.reindexes.standings(move)
            rows, has_more = await self._page(move, PageRequest(limit=limit), standing=None)
        return WorkspaceReindexStart.of(
            request,
            started=len(started),
            refusals=refusals,
            counts=_counts_of(standings),
            cost=_share(price, sum(texts[store_id] for store_id in started), whole) if started else None,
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
        texts: dict[str, int | None] = dict.fromkeys(sorted(work.model for work in checked.values()))
        for work in checked.values():
            if work.spends:
                texts[work.model] = (texts[work.model] or 0) + work.text_bytes
        refused = await payments.admit_all(texts)
        ready = [run for run in paused if run.model not in refused]
        resumed, failed = await self._resume_each(caller, ready[:_RESUMED_AT_ONCE], checked, request, ends=ends)
        async with self._uow:
            now_paused = await self._repos.reindexes.paused(caller.audience)
        done = {run.id for run in resumed}
        still = [run for run in now_paused if run.id not in done]
        reasons = {run.id: refused.get(run.model) or failed.get(run.id) for run in still}
        final = sum(reason is not None and reason not in _PASSING for reason in reasons.values())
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
        *,
        ends: float,
    ) -> tuple[list[PausedRun], dict[str, ModelRefusal]]:
        """Those resumed, and why each of the others that failed did. One at least is tried, whatever the time."""
        resumed: list[PausedRun] = []
        failed: dict[str, ModelRefusal] = {}
        for nth, run in enumerate(runs):
            if nth and time.monotonic() >= ends:
                break
            try:
                await self._resume_one(caller, run, checked[run.id], request, lock_wait=_lock_wait(failed.values()))
            except (ReindexNotPausedError, VectorStoreBeingRemovedError, VectorStoreNotFoundError):
                # Somebody else resumed or cancelled it, or deleted its store, since it was listed.
                continue
            except _StoreGrewError:
                failed[run.id] = _GREW
            except DATABASE_ERRORS as exc:
                failed[run.id] = _failure(run.store_id, exc)
            else:
                resumed.append(run)
        return resumed, failed

    async def _resume_one(
        self,
        caller: StoreCaller,
        paused: PausedRun,
        checked: _Work,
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
                if (await _left_of(self._repos, store, run, request)).exceeds(checked):
                    raise _StoreGrewError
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
        *,
        ends: float,
    ) -> tuple[list[str], list[WorkspaceReindexRefusal]]:
        """The stores whose run was started, and those that failed. Each in a step of its own, so none waits on the
        locks of the others and those started stay started. One at least is tried, whatever the time.
        """
        whole = sum(texts.values())
        started: list[str] = []
        failed: dict[str, ModelRefusal] = {}
        for nth, (store_id, text_bytes) in enumerate(texts.items()):
            if nth and time.monotonic() >= ends:
                break
            try:
                cost = _share(price, text_bytes, whole)
                wait = _lock_wait(failed.values())
                if await self._start_one(caller, store_id, request, text_bytes=text_bytes, cost=cost, lock_wait=wait):
                    started.append(store_id)
            except _StoreGrewError:
                failed[store_id] = _GREW
            except DATABASE_ERRORS as exc:
                failed[store_id] = _failure(store_id, exc)
        return started, [
            WorkspaceReindexRefusal(vector_store_id=store_id, refusal=_refusal(why))
            for store_id, why in itertools.islice(failed.items(), _ANSWERED_AT_MOST)
        ]

    async def _start_one(
        self,
        caller: StoreCaller,
        store_id: str,
        request: VectorStoreReindexCreateRequest,
        *,
        text_bytes: int,
        cost: Decimal | None,
        lock_wait: int,
    ) -> bool:
        """False when the store changed since it was listed. The answer says how it stands now."""
        model, dimension = request.embedding_model, request.embedding_dimension
        try:
            with refusing_a_deleted_caller():
                async with self._uow:
                    await self._repos.stores.limit_lock_waits(lock_wait)
                    store = await reached_store(self._repos, caller, store_id, lock=True)
                    _refuse_removed(store)
                    if await already_moving(self._repos, store, model=model, dimension=dimension) is not None:
                        return False
                    size = (await self._repos.files.searchable_sizes([store_id])).get(store_id, _NOTHING)
                    if size.text_bytes > text_bytes:
                        raise _StoreGrewError
                    await start_reindex(
                        self._repos,
                        store,
                        model=model,
                        dimension=dimension,
                        payer=_payer(caller),
                        skip_failed_files=request.skip_failed_files,
                        estimated_cost=cost,
                    )
        except (
            ReindexInProgressError,
            ReindexUnnecessaryError,
            VectorStoreBeingRemovedError,
            VectorStoreNotFoundError,
        ):
            return False
        return True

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
        moved: list[SearchedModel],
        reached: ReachedModel | None,
        payments: ReindexPayments,
    ) -> SearchAccess | None:
        """Of the keys that can search one of the stores to move or moving today."""
        if reached is None:
            return None
        # What a search of each store embeds with today, None where that is not known, and after the move.
        searched: dict[VectorStoreVisibility, set[tuple[str | None, str]]] = {
            seen_by: set() for seen_by in VectorStoreVisibility
        }
        for one in moved:
            current = one.target
            if current is None and (named := await payments.reached(one.model)) is not None:
                current = named.target
            searched[one.visibility].add((current, one.becomes or reached.target))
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


def _model_of(move: WorkspaceMove, moved: list[SearchedModel]) -> str:
    """The one asked for by name, unless every store left is moving already: the name may reach another by now, or
    none.
    """
    prepared = sorted({one.becomes for one in moved if one.becomes is not None})
    return prepared[0] if prepared and all(one.becomes is not None for one in moved) else move.model


def _move(caller: StoreCaller, target: ReindexTarget) -> WorkspaceMove:
    return WorkspaceMove(caller.audience, target.embedding_model, target.embedding_dimension)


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
