"""Re-indexes as an API caller sees them: started, followed, resumed, cancelled, and their old index deleted.

What a run costs, and whether the caller's key may pay it, is asked outside any Unit of Work: that reaches budgets,
prices and providers. The store is read again, locked, before anything is written.
"""

import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Protocol

from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.vector_stores_exceptions import (
    FileReadingRequiredError,
    InferenceRequiredError,
    OldIndexBackInUseError,
    ReindexInProgressError,
    ReindexNotCompletedError,
    ReindexNotFoundError,
    ReindexNotPausedError,
    ReindexUndoesNothingError,
    VectorStoreBeingRemovedError,
    VectorStoreFileNotFoundError,
)
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    VectorStore,
    VectorStoreFileStatus,
    VectorStoreJobStatus,
    VectorStoreReindex,
    VectorStoreReindexStatus,
    VectorStoreVisibility,
)
from gateway.repositories.vector_stores import IndexProgress, LeftOut, PageCut, ReindexedFile, VectorStoreRepositories
from gateway.schemas.vector_stores import (
    FileCounts,
    ReindexTarget,
    SearchAccess,
    VectorStoreReindexCreateRequest,
    VectorStoreReindexEstimate,
    VectorStoreReindexFile,
    VectorStoreReindexFileList,
    VectorStoreReindexList,
    VectorStoreReindexObject,
    VectorStoreReindexResumeRequest,
)
from gateway.services.api_keys import KeyModels
from gateway.services.model_access import is_model_allowed
from gateway.services.vector_stores._ingestion import safe_text_limit
from gateway.services.vector_stores._reindexes import (
    ReindexPayer,
    already_moving,
    cancel_reindex,
    first_built,
    model_of,
    old_index_is_made,
    resume_reindex,
    roll_back_reindex,
    rolling_back,
    start_reindex,
)
from gateway.services.vector_stores._reindexing import drop_old_index
from gateway.services.vector_stores._removals import late_writes_window
from gateway.services.vector_stores._service import (
    PageRequest,
    StoreCaller,
    could_be_an_id,
    reached_store,
    refusing_a_deleted_caller,
)
from gateway.types.key_scope import KeyScope

SEARCH_SCOPES = (KeyScope.VECTOR_STORES_READ, KeyScope.FILES_READ, KeyScope.INFERENCE_RUN)
# Indexes are numbered from 1, so none serves a file here: what is missing from it is everything searchable.
_NO_INDEX = 0
# How often a start, a resume or a return asks because uploads ended while it asked. After that it goes on: the
# workers check every call, as they do for a file added later.
_ADMISSIONS = 3


@dataclass(frozen=True)
class EmbeddingPrice:
    cost_usd: Decimal | None
    """None where the model has no known price."""


@dataclass(frozen=True)
class ReachedModel:
    target: str
    """The provider:model."""
    text_limit: int | None
    """The most tokens it takes in one text, None where that is not known."""


def _undoes_nothing(store: VectorStore, run: VectorStoreReindex, reached: ReachedModel | None) -> bool:
    """Whether the store would go back to the model it uses. A start only compares names, and before the first upload
    nothing says what the earlier one reaches.
    """
    if old_index_is_made(run) or reached is None or reached.target != store.embedding_target:
        return False
    earlier = run.from_embedding_dimension if run.from_dimension_requested else None
    current = store.embedding_dimension if store.embedding_dimension_requested else None
    return earlier in (current, store.embedding_dimension)


@dataclass(frozen=True)
class ModelRefusal:
    code: str
    message: str
    passes: bool = False
    """Whether the same call can work later with nothing put right."""


@dataclass(frozen=True)
class _Work:
    """What the workers have left to embed for a run, and with which model."""

    model: str
    text_bytes: int
    spends: bool

    def exceeds(self, admitted: "_Work") -> bool:
        return (
            self.model != admitted.model
            or self.text_bytes > admitted.text_bytes
            or (self.spends and not admitted.spends)
        )


async def _left_of(
    repos: VectorStoreRepositories,
    store: VectorStore,
    run: VectorStoreReindex,
    request: VectorStoreReindexResumeRequest,
) -> _Work:
    """What resuming this run this way would have the workers do."""
    if run.status != VectorStoreReindexStatus.PAUSED:
        raise ReindexNotPausedError(run.status)
    left_out = LeftOut(
        run.id,
        skipped=not request.retry_skipped_files,
        failed_before_pause=run.pauses if request.skip_failed_files else None,
    )
    left = await repos.files.missing_size(store.id, run.to_index_version, besides=left_out)
    return _Work(
        model=await model_of(repos, run),
        text_bytes=left.text_bytes,
        # Preparing the new index embeds a few samples, whatever the files.
        spends=left.text_bytes > 0 or run.to_embedding_target is None,
    )


class ReindexPayments(Protocol):
    """The calling key, as whoever pays for the embedding calls. ``text_bytes`` is all the text still to embed."""

    async def count_request(self) -> None:
        """Against the key's rate limit, which refuses. What is asked afterwards counts no more."""
        ...

    async def reached(self, model: str) -> ReachedModel | None:
        """What this name resolves to for the key, None when it does not."""
        ...

    async def admit(self, model: str, *, text_bytes: int) -> EmbeddingPrice:
        """Refuses as an embeddings call of that much text would be, budgets included. Nothing is sent or spent."""
        ...

    async def admit_all(self, texts: Mapping[str, int | None]) -> dict[str, ModelRefusal]:
        """As ``admit``, for several models that must all fit the budgets together, each with its text: None where
        nothing is to be embedded, which needs no budget. Raises when the set does not fit. A model refused for
        itself is answered, and counts for nothing in the set.
        """
        ...

    async def admit_again(self, model: str, texts: Mapping[str, int | None]) -> EmbeddingPrice | ModelRefusal:
        """As ``admit_all``, once the texts of an admitted call have changed for ``model``: what that one costs now, or
        what refuses it or the set. It counts as part of the same request.
        """
        ...

    async def price(self, model: str, *, text_bytes: int) -> EmbeddingPrice:
        """As ``admit``, but neither what is left to spend nor a price that is missing refuses."""
        ...


class WorkspaceKeys(Protocol):
    async def models_of_keys_holding(
        self, workspace_id: uuid.UUID, scopes: Collection[KeyScope]
    ) -> list[KeyModels]: ...


class VectorStoreReindexes:
    def __init__(
        self, uow: UnitOfWork, repositories: VectorStoreRepositories, *, keys: WorkspaceKeys, config: GatewayConfig
    ) -> None:
        self._uow = uow
        self._repos = repositories
        self._keys = keys
        self._config = config

    async def estimate(
        self, caller: StoreCaller, store_id: str, target: ReindexTarget, payments: ReindexPayments
    ) -> VectorStoreReindexEstimate:
        """For a re-index already under way with this target, what is left of it."""
        model, dimension = target.embedding_model, target.embedding_dimension
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            _refuse_removed(store)
            try:
                run = await already_moving(self._repos, store, model=model, dimension=dimension)
            except ReindexInProgressError:
                run = None
            left = (
                await self._repos.files.missing_size(store.id, _NO_INDEX)
                if run is None
                else await self._repos.files.missing_size(
                    store.id, run.to_index_version, besides=LeftOut(run.id, skipped=True)
                )
            )
            if run is not None:
                model = await model_of(self._repos, run)
        price = await payments.price(model, text_bytes=left.text_bytes)
        reached = await payments.reached(model)
        return VectorStoreReindexEstimate.of(
            store,
            target,
            files=left.count,
            chunks=left.chunks,
            text_bytes=left.text_bytes,
            cost=price.cost_usd,
            text_limit=None if reached is None else safe_text_limit(reached.text_limit),
            search_access=await self._search_access(store, reached, payments),
        )

    async def start(
        self,
        caller: StoreCaller,
        store_id: str,
        request: VectorStoreReindexCreateRequest,
        payments: ReindexPayments,
    ) -> VectorStoreReindexObject:
        _require_embedding(caller)
        model, dimension = request.embedding_model, request.embedding_dimension
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            _refuse_removed(store)
            # Answered from here: it may end meanwhile, and the start below would then begin one nobody checked.
            run = await already_moving(self._repos, store, model=model, dimension=dimension)
            if run is not None:
                model = await model_of(self._repos, run)
                counts = await self._counts([run])
            else:
                size = (await self._repos.files.missing_size(store.id, _NO_INDEX)).text_bytes
        asked = 0
        while run is None:
            admitted = size
            price = await payments.admit(model, text_bytes=admitted)
            asked += 1
            with refusing_a_deleted_caller():
                async with self._uow:
                    store = await reached_store(self._repos, caller, store_id, lock=True)
                    _refuse_removed(store)
                    size = (await self._repos.files.missing_size(store.id, _NO_INDEX)).text_bytes
                    if (
                        size > admitted
                        and asked < _ADMISSIONS
                        and await already_moving(self._repos, store, model=model, dimension=dimension) is None
                    ):
                        continue
                    run = await start_reindex(
                        self._repos,
                        store,
                        model=model,
                        dimension=dimension,
                        payer=_payer(caller),
                        skip_failed_files=request.skip_failed_files,
                        estimated_cost=price.cost_usd,
                    )
                    model = await model_of(self._repos, run)
                    counts = await self._counts([run])
        access = await self._search_access(store, await payments.reached(model), payments)
        return VectorStoreReindexObject.of(run, counts=counts[run.id], search_access=access)

    async def list_all_runs(
        self, caller: StoreCaller, page: PageRequest, *, status: str | None
    ) -> VectorStoreReindexList:
        """Of every store the caller reaches."""
        async with self._uow:
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._cursor_reached(caller, page.after),
                before=await self._cursor_reached(caller, page.before),
            )
            return await self._listed(
                cut, await self._repos.reindexes.page_reached(caller.audience, cut, status=status)
            )

    async def list_runs(self, caller: StoreCaller, store_id: str, page: PageRequest) -> VectorStoreReindexList:
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._cursor(store.id, page.after),
                before=await self._cursor(store.id, page.before),
            )
            return await self._listed(cut, await self._repos.reindexes.page(store.id, cut))

    async def _listed(self, cut: PageCut, found: Sequence[VectorStoreReindex]) -> VectorStoreReindexList:
        rows = list(found[: cut.limit])
        if not cut.reads_forward:
            rows.reverse()
        counts = await self._counts(rows)
        data = [VectorStoreReindexObject.of(row, counts=counts[row.id]) for row in rows]
        return VectorStoreReindexList(
            data=data,
            first_id=data[0].id if data else None,
            last_id=data[-1].id if data else None,
            has_more=len(found) > cut.limit,
        )

    async def get(self, caller: StoreCaller, store_id: str, reindex_id: str) -> VectorStoreReindexObject:
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            return await self._shown(await self._run(store, reindex_id))

    async def list_files(
        self, caller: StoreCaller, store_id: str, reindex_id: str, page: PageRequest, *, status: str | None
    ) -> VectorStoreReindexFileList:
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            run = await self._run(store, reindex_id)
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._file_cursor(store.id, page.after),
                before=await self._file_cursor(store.id, page.before),
            )
            rows = await self._repos.files.page_of_run(run, cut, status=status)
            has_more = len(rows) > page.limit
            rows = rows[: page.limit]
            if not cut.reads_forward:
                rows.reverse()
            data = [_file_of(run, row) for row in rows]
        return VectorStoreReindexFileList(
            data=data,
            first_id=data[0].id if data else None,
            last_id=data[-1].id if data else None,
            has_more=has_more,
        )

    async def resume(
        self,
        caller: StoreCaller,
        store_id: str,
        reindex_id: str,
        request: VectorStoreReindexResumeRequest,
        payments: ReindexPayments,
    ) -> VectorStoreReindexObject:
        """The caller's key pays from here on."""
        _require_embedding(caller)
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            _refuse_removed(store)
            run = await self._run(store, reindex_id)
            work = await _left_of(self._repos, store, run, request)
        asked = 0
        while True:
            admitted = work
            await (payments.admit if work.spends else payments.price)(work.model, text_bytes=work.text_bytes)
            asked += 1
            with refusing_a_deleted_caller():
                async with self._uow:
                    store, run = await self._locked(caller, store_id, reindex_id)
                    work = await _left_of(self._repos, store, run, request)
                    if work.exceeds(admitted) and asked < _ADMISSIONS:
                        continue
                    run = await resume_reindex(
                        self._repos,
                        run,
                        payer=_payer(caller),
                        now=_now(),
                        skip_failed_files=request.skip_failed_files,
                        retry_skipped_files=request.retry_skipped_files,
                    )
                    return await self._shown(run)

    async def cancel(self, caller: StoreCaller, store_id: str, reindex_id: str) -> VectorStoreReindexObject:
        async with self._uow:
            store, run = await self._locked(caller, store_id, reindex_id)
            now = _now()
            run = await cancel_reindex(self._repos, store, run, now=now, late_until=self._late_until(now))
            return await self._shown(run)

    async def roll_back(
        self, caller: StoreCaller, store_id: str, reindex_id: str, payments: ReindexPayments
    ) -> VectorStoreReindexObject:
        """The caller's key pays for the files added since, which the old index does not have yet."""
        _require_embedding(caller)
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            _refuse_removed(store)
            run = await self._run(store, reindex_id)
            begun = await rolling_back(self._repos, store, run, now=_now())
            work = await self._left_to_go_back(store, run)
            if begun is not None:
                counts = await self._counts([begun])
        asked = 0
        while begun is None:
            admitted = work
            price = await (payments.admit if work.spends else payments.price)(work.model, text_bytes=work.text_bytes)
            reached = await payments.reached(work.model)
            asked += 1
            with refusing_a_deleted_caller():
                async with self._uow:
                    store, run = await self._locked(caller, store_id, reindex_id)
                    work = await self._left_to_go_back(store, run)
                    if await rolling_back(self._repos, store, run, now=_now()) is None:
                        if work.exceeds(admitted) and asked < _ADMISSIONS:
                            continue
                        if _undoes_nothing(store, run, reached):
                            raise ReindexUndoesNothingError(run.from_embedding_model, store.embedding_model)
                    begun = await roll_back_reindex(
                        self._repos, store, run, payer=_payer(caller), now=_now(), estimated_cost=price.cost_usd
                    )
                    counts = await self._counts([begun])
        reached = await payments.reached(begun.to_embedding_target or work.model)
        access = await self._search_access(store, reached, payments)
        return VectorStoreReindexObject.of(begun, counts=counts[begun.id], search_access=access)

    async def _left_to_go_back(self, store: VectorStore, run: VectorStoreReindex) -> _Work:
        """What undoing this run would have the workers do."""
        first = await first_built(self._repos, run)
        left_out = None if first is None else LeftOut(first.id, every=True)
        left = await self._repos.files.missing_size(store.id, run.from_index_version, besides=left_out)
        return _Work(
            # Its name may reach another model by now, or none.
            model=run.from_embedding_target or run.from_embedding_model,
            text_bytes=left.text_bytes,
            # Making the index embeds a few samples, whatever the files.
            spends=left.text_bytes > 0 or not old_index_is_made(run),
        )

    async def delete_old_index(self, caller: StoreCaller, store_id: str, reindex_id: str) -> VectorStoreReindexObject:
        """Answers without reaching the database: a worker drops the collection afterwards."""
        async with self._uow:
            store, run = await self._locked(caller, store_id, reindex_id)
            if run.status != VectorStoreReindexStatus.COMPLETED:
                raise ReindexNotCompletedError(run.status)
            if run.old_index_removed_at is None:
                if run.old_index_kept_until is None:
                    raise OldIndexBackInUseError
                active = await self._repos.reindexes.active(store.id)
                if active is not None and store.index_version == run.to_index_version:
                    # The store may be going back to it, or a file still only in it can be on its way to the next one,
                    # and dropping it now would fail that file for missing the index in between.
                    raise ReindexInProgressError(active.id, active.to_embedding_model)
                now = _now()
                await drop_old_index(self._repos, store, run, now=now, late_until=self._late_until(now))
                # So the job that waited for the kept index to expire ends.
                await self._repos.jobs.wake_reindex(run.id, now)
            return await self._shown(run)

    async def _locked(
        self, caller: StoreCaller, store_id: str, reindex_id: str
    ) -> tuple[VectorStore, VectorStoreReindex]:
        store = await reached_store(self._repos, caller, store_id, lock=True)
        _refuse_removed(store)
        return store, await self._run(store, reindex_id, lock=True)

    async def _run(self, store: VectorStore, reindex_id: str, *, lock: bool = False) -> VectorStoreReindex:
        if not could_be_an_id(reindex_id):
            raise ReindexNotFoundError
        runs = self._repos.reindexes
        run = await (runs.locked if lock else runs.by_id)(reindex_id)
        if run is None or run.vector_store_id != store.id:
            raise ReindexNotFoundError
        return run

    async def _cursor(self, store_id: str, reindex_id: str | None) -> tuple[datetime, str] | None:
        if reindex_id is None:
            return None
        cursor = await self._repos.reindexes.cursor_of(store_id, reindex_id) if could_be_an_id(reindex_id) else None
        if cursor is None:
            raise ReindexNotFoundError
        return cursor

    async def _cursor_reached(self, caller: StoreCaller, reindex_id: str | None) -> tuple[datetime, str] | None:
        if reindex_id is None:
            return None
        runs = self._repos.reindexes
        cursor = await runs.cursor_reached(reindex_id, caller.audience) if could_be_an_id(reindex_id) else None
        if cursor is None:
            raise ReindexNotFoundError
        return cursor

    async def _file_cursor(self, store_id: str, file_id: str | None) -> tuple[datetime, str] | None:
        if file_id is None:
            return None
        cursor = await self._repos.files.cursor_of(store_id, file_id) if could_be_an_id(file_id) else None
        if cursor is None:
            raise VectorStoreFileNotFoundError
        return cursor

    async def _shown(self, run: VectorStoreReindex) -> VectorStoreReindexObject:
        return VectorStoreReindexObject.of(run, counts=(await self._counts([run]))[run.id])

    async def _counts(self, runs: Collection[VectorStoreReindex]) -> dict[str, FileCounts]:
        """An active run counts every file the store has to bring over, queued yet or not; one that ended, the files
        it took up.
        """
        progress = await self._repos.files.progress([run.id for run in runs if run.status in ACTIVE_REINDEX])
        tallies = await self._repos.jobs.reindex_tallies([run.id for run in runs if run.status not in ACTIVE_REINDEX])
        counts: dict[str, FileCounts] = {}
        for run in runs:
            tally = tallies.get(run.id)
            if tally is None:
                now = progress.get(run.id, IndexProgress(0, 0, 0))
                counts[run.id] = FileCounts(
                    in_progress=now.missing - now.failed,
                    completed=now.total - now.missing,
                    failed=now.failed,
                    total=now.total,
                )
                continue
            counts[run.id] = FileCounts(
                in_progress=tally.get(VectorStoreJobStatus.QUEUED, 0) + tally.get(VectorStoreJobStatus.RUNNING, 0),
                completed=tally.get(VectorStoreJobStatus.SUCCEEDED, 0),
                failed=tally.get(VectorStoreJobStatus.FAILED, 0),
                cancelled=tally.get(VectorStoreJobStatus.CANCELLED, 0),
                total=sum(tally.values()),
            )
        return counts

    async def _search_access(
        self, store: VectorStore, reached: ReachedModel | None, payments: ReindexPayments
    ) -> SearchAccess | None:
        if reached is None:
            return None
        current = store.embedding_target
        if current is None and (named := await payments.reached(store.embedding_model)) is not None:
            current = named.target
        keys = [
            key
            for key in await self._keys.models_of_keys_holding(store.workspace_id, SEARCH_SCOPES)
            if (store.visibility == VectorStoreVisibility.WORKSPACE or key.user_id == store.created_by)
            and (current is None or is_model_allowed(key.allowed_models, current))
        ]
        without = sum(not is_model_allowed(key.allowed_models, reached.target) for key in keys)
        return SearchAccess(active_keys=len(keys), keys_without_model=without)

    def _late_until(self, now: datetime) -> datetime:
        return now + late_writes_window(self._config)


def _file_of(run: VectorStoreReindex, row: ReindexedFile) -> VectorStoreReindexFile:
    failed = row.status == VectorStoreFileStatus.FAILED
    return VectorStoreReindexFile.model_validate(
        {
            "id": row.file_id,
            "created_at": int(row.created_at.timestamp()),
            "vector_store_id": run.vector_store_id,
            "reindex_id": run.id,
            "status": row.status,
            "skipped": failed and (row.waived or run.status == VectorStoreReindexStatus.COMPLETED),
            "last_error": {"code": row.last_error_code or "server_error", "message": row.last_error or ""}
            if failed
            else None,
        }
    )


def _now() -> datetime:
    return datetime.now(UTC)


def _payer(caller: StoreCaller) -> ReindexPayer:
    return ReindexPayer(caller.api_key_id, caller.user_id, caller.client_country)


def _require_embedding(caller: StoreCaller) -> None:
    """A run reads the files again where their text is gone, and embeds them, on the caller's behalf."""
    if not caller.may_read_files:
        raise FileReadingRequiredError
    if not caller.may_run_inference:
        raise InferenceRequiredError


def _refuse_removed(store: VectorStore) -> None:
    if store.removing_at is not None:
        raise VectorStoreBeingRemovedError
