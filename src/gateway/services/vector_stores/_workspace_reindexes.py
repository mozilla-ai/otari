"""Moving every vector store of a workspace to one embedding model: one run per store, started as a caller starts one.

Nothing records the move as a whole. How far it is, and what a second call still has to start, is read from the stores
and their runs, so a call that stops part way leaves nothing to repair.
"""

import time
from collections.abc import Collection
from datetime import UTC, datetime
from decimal import Decimal

from gateway.core.database import DATABASE_ERRORS, describe_database_error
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
    StandingStore,
    StoreMove,
    VectorStoreRepositories,
    WorkspaceMove,
)
from gateway.schemas.vector_stores import (
    EmbeddingSettings,
    ReindexTarget,
    ResumeRefusal,
    SearchAccess,
    StoreMoveSize,
    StoreStandings,
    VectorStoreReindexCreateRequest,
    VectorStoreReindexResumeRequest,
    WorkspaceReindexEstimate,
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
    _payer,
    _refuse_removed,
    _require_embedding,
)
from gateway.services.vector_stores._reindexes import already_moving, resume_reindex, start_reindex
from gateway.services.vector_stores._service import (
    PageRequest,
    StoreCaller,
    could_be_an_id,
    reached_store,
    refusing_a_deleted_caller,
)

_STORES_AT_ONCE = 100
# Below the minute after which a proxy usually gives up on an answer. The stores left are for the next call.
_STARTING_SECONDS = 20.0
_RESUMED_AT_ONCE = 500
_NOT_WRITTEN = ModelRefusal("server_error", "The database refused the change. Make the same call again.")
_NOTHING = MissingFiles(0, 0, 0)

_Standings = dict[StoreMove, dict[VectorStoreVisibility, int]]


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
            size = await self._repos.files.searchable_size_of_all(move.to_move())
            rows, has_more = await self._page(move, page, standing=standing)
            sizes = await self._repos.files.searchable_sizes(
                [row.store_id for row in rows if row.standing == StoreMove.TO_MOVE]
            )
        model = target.embedding_model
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
            search_access=await self._search_access(caller, move, reached, payments),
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
        async with self._uow:
            to_move = sum((await self._repos.reindexes.standings(move))[StoreMove.TO_MOVE].values())
            size = await self._repos.files.searchable_size_of_all(move.to_move())
        price = await payments.admit(request.embedding_model, text_bytes=size.text_bytes) if to_move else None
        # Asked before any start: a store that refuses rolls its step back, and the calling key's row is then no
        # longer loaded.
        reached = await payments.reached(request.embedding_model)
        access = await self._search_access(caller, move, reached, payments)
        started, cost = 0, None
        if price is not None:
            started, begun = await self._start_each(caller, move, request, size, price)
            cost = _share(price, begun, size.text_bytes) if started else None
        async with self._uow:
            standings = await self._repos.reindexes.standings(move)
            rows, has_more = await self._page(move, PageRequest(limit=limit), standing=None)
        return WorkspaceReindexStart.of(
            request,
            started=started,
            counts=_counts_of(standings),
            cost=cost,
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
        async with self._uow:
            paused = await self._repos.reindexes.paused_by_model(caller.audience)
            left = await self._repos.files.left_of_paused(
                caller.audience, skip_failed=request.skip_failed_files, retry_skipped=request.retry_skipped_files
            )
        refused = await payments.admit_all(
            {
                model: left.get(model, 0) if left.get(model) or runs.unprepared else None
                for model, runs in paused.items()
            }
        )
        admitted = paused.keys() - refused.keys()
        entries, taken = await self._resume_each(caller, admitted, request)
        resumed = sum(entry.resumed for entry in entries)
        failed = len(entries) - resumed
        entries.sort(key=lambda entry: not entry.resumed)
        if refused and len(entries) < _RESUMED_AT_ONCE:
            async with self._uow:
                rows = await self._repos.reindexes.paused_to(
                    caller.audience, refused, after=None, limit=_RESUMED_AT_ONCE - len(entries)
                )
            entries += [_resumed(run_id, store_id, refused[model]) for run_id, store_id, model in rows]
        return WorkspaceReindexResume(
            resumed=resumed,
            refused=failed + sum(paused[model].count for model in refused),
            left=max(sum(paused[model].count for model in admitted) - taken, 0),
            data=entries,
        )

    async def _resume_each(
        self, caller: StoreCaller, models: Collection[str], request: VectorStoreReindexResumeRequest
    ) -> tuple[list[WorkspaceReindexResumeStore], int]:
        """What became of each paused run to one of ``models``, and how many this looked at. In the order of their
        ids, so one that pauses again meanwhile is not taken twice.
        """
        ends = time.monotonic() + _STARTING_SECONDS
        entries: list[WorkspaceReindexResumeStore] = []
        taken, after = 0, None
        while models and taken < _RESUMED_AT_ONCE:
            async with self._uow:
                rows = await self._repos.reindexes.paused_to(
                    caller.audience, models, after=after, limit=_STORES_AT_ONCE
                )
            for run_id, store_id, _model in rows:
                if time.monotonic() >= ends:
                    return entries, taken
                taken += 1
                try:
                    await self._resume_one(caller, store_id, run_id, request)
                except (ReindexNotPausedError, VectorStoreBeingRemovedError, VectorStoreNotFoundError):
                    # Somebody else resumed or cancelled it, or deleted its store, since it was listed.
                    continue
                except DATABASE_ERRORS as exc:
                    logger.warning(
                        "Could not resume the re-index of vector store %s: %s", store_id, describe_database_error(exc)
                    )
                    entries.append(_resumed(run_id, store_id, _NOT_WRITTEN))
                else:
                    entries.append(_resumed(run_id, store_id, None))
            if len(rows) < _STORES_AT_ONCE:
                break
            after = rows[-1][0]
        return entries, taken

    async def _resume_one(
        self, caller: StoreCaller, store_id: str, run_id: str, request: VectorStoreReindexResumeRequest
    ) -> None:
        with refusing_a_deleted_caller():
            async with self._uow:
                _refuse_removed(await reached_store(self._repos, caller, store_id, lock=True))
                run = await self._repos.reindexes.locked(run_id)
                if run is None:
                    raise VectorStoreNotFoundError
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
        move: WorkspaceMove,
        request: VectorStoreReindexCreateRequest,
        whole: MissingFiles,
        price: EmbeddingPrice,
    ) -> tuple[int, int]:
        """How many runs were started, and the bytes of text they embed. Each store in a step of its own, so none
        waits on the locks of the others and those started stay started.
        """
        ends = time.monotonic() + _STARTING_SECONDS
        started, begun, after = 0, 0, None
        while True:
            async with self._uow:
                store_ids = await self._repos.reindexes.stores_to_move(move, after=after, limit=_STORES_AT_ONCE)
                sizes = await self._repos.files.searchable_sizes(store_ids)
            for store_id in store_ids:
                if time.monotonic() >= ends:
                    return started, begun
                text_bytes = sizes.get(store_id, _NOTHING).text_bytes
                if await self._start_one(caller, store_id, request, _share(price, text_bytes, whole.text_bytes)):
                    started += 1
                    begun += text_bytes
            if len(store_ids) < _STORES_AT_ONCE:
                return started, begun
            after = store_ids[-1]

    async def _start_one(
        self, caller: StoreCaller, store_id: str, request: VectorStoreReindexCreateRequest, cost: Decimal | None
    ) -> bool:
        model, dimension = request.embedding_model, request.embedding_dimension
        try:
            with refusing_a_deleted_caller():
                async with self._uow:
                    store = await reached_store(self._repos, caller, store_id, lock=True)
                    _refuse_removed(store)
                    if await already_moving(self._repos, store, model=model, dimension=dimension) is not None:
                        return False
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
            # It changed since it was listed, and the answer says how it stands now.
            return False
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Could not start the re-index of vector store %s: %s", store_id, describe_database_error(exc)
            )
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
        self, caller: StoreCaller, move: WorkspaceMove, reached: ReachedModel | None, payments: ReindexPayments
    ) -> SearchAccess | None:
        """Of the keys that can search one of the stores to move or moving today."""
        if reached is None:
            return None
        async with self._uow:
            moved = await self._repos.reindexes.models_moved(move)
        searched: dict[VectorStoreVisibility, set[str | None]] = {seen_by: set() for seen_by in VectorStoreVisibility}
        for one in moved:
            current = one.target
            if current is None and (named := await payments.reached(one.model)) is not None:
                current = named.target
            searched[one.visibility].add(current)
        keys = [
            key
            for key in (await self._keys.models_of_keys_holding(caller.workspace_id, SEARCH_SCOPES) if moved else [])
            if any(
                target is None or is_model_allowed(key.allowed_models, target)
                for seen_by, targets in searched.items()
                # The only private stores a caller reaches are their own user's.
                if seen_by == VectorStoreVisibility.WORKSPACE or key.user_id == caller.user_id
                for target in targets
            )
        ]
        without = sum(not is_model_allowed(key.allowed_models, reached.target) for key in keys)
        return SearchAccess(active_keys=len(keys), keys_without_model=without)


def _move(caller: StoreCaller, target: ReindexTarget) -> WorkspaceMove:
    return WorkspaceMove(caller.audience, target.embedding_model, target.embedding_dimension)


def _resumed(run_id: str, store_id: str, refusal: ModelRefusal | None) -> WorkspaceReindexResumeStore:
    return WorkspaceReindexResumeStore(
        vector_store_id=store_id,
        reindex_id=run_id,
        resumed=refusal is None,
        refusal=None if refusal is None else ResumeRefusal(code=refusal.code, message=refusal.message),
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
