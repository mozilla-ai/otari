"""Re-indexes as an API caller sees them: started, followed, resumed, cancelled, and their old index deleted.

What a run costs, and whether the caller's key may pay it, is asked outside any Unit of Work: that reaches budgets,
prices and providers. The store is read again, locked, before anything is written.
"""

import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Protocol

from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.vector_stores_exceptions import (
    FileReadingRequiredError,
    InferenceRequiredError,
    ReindexNotCompletedError,
    ReindexNotFoundError,
    ReindexNotPausedError,
    VectorStoreBeingRemovedError,
)
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    VectorStore,
    VectorStoreJobStatus,
    VectorStoreReindex,
    VectorStoreReindexStatus,
    VectorStoreVisibility,
)
from gateway.repositories.vector_stores import PageCut, VectorStoreRepositories
from gateway.schemas.vector_stores import (
    FileCounts,
    SearchAccess,
    VectorStoreReindexCreateRequest,
    VectorStoreReindexList,
    VectorStoreReindexObject,
    VectorStoreReindexResumeRequest,
)
from gateway.services.api_keys import KeyModels
from gateway.services.model_access import is_model_allowed
from gateway.services.vector_stores._reindexes import (
    ReindexPayer,
    already_moving,
    cancel_reindex,
    resume_reindex,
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


@dataclass(frozen=True)
class EmbeddingPrice:
    cost_usd: Decimal | None
    """None where the model has no known price."""


class ReindexPayments(Protocol):
    """The calling key, as whoever pays for the embedding calls."""

    def reaches(self, model: str) -> str | None:
        """The provider:model this name resolves to for the key, None when it does not."""
        ...

    async def admit(self, model: str, *, text_bytes: int) -> EmbeddingPrice:
        """Refuses as an embeddings call of that much text would be, budgets included. Nothing is sent or spent."""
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
                counts = await self._counts([run])
            else:
                _files, size = await self._repos.files.missing_bytes(store.id, _NO_INDEX)
        if run is None:
            await payments.admit(model, text_bytes=size)
            with refusing_a_deleted_caller():
                async with self._uow:
                    store = await reached_store(self._repos, caller, store_id, lock=True)
                    _refuse_removed(store)
                    run = await start_reindex(
                        self._repos,
                        store,
                        model=model,
                        dimension=dimension,
                        payer=_payer(caller),
                        skip_failed_files=request.skip_failed_files,
                    )
                    counts = await self._counts([run])
        access = await self._search_access(store, payments.reaches(model))
        return VectorStoreReindexObject.of(run, counts=counts[run.id], search_access=access)

    async def list_runs(self, caller: StoreCaller, store_id: str, page: PageRequest) -> VectorStoreReindexList:
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            cut = PageCut(
                limit=page.limit,
                ascending=page.order == "asc",
                after=await self._cursor(store.id, page.after),
                before=await self._cursor(store.id, page.before),
            )
            rows = list(await self._repos.reindexes.page(store.id, cut))
            has_more = len(rows) > page.limit
            rows = rows[: page.limit]
            if not cut.reads_forward:
                rows.reverse()
            counts = await self._counts(rows)
            data = [VectorStoreReindexObject.of(row, counts=counts[row.id]) for row in rows]
        return VectorStoreReindexList(
            data=data,
            first_id=data[0].id if data else None,
            last_id=data[-1].id if data else None,
            has_more=has_more,
        )

    async def get(self, caller: StoreCaller, store_id: str, reindex_id: str) -> VectorStoreReindexObject:
        async with self._uow:
            store = await reached_store(self._repos, caller, store_id)
            return await self._shown(await self._run(store, reindex_id))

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
            if run.status != VectorStoreReindexStatus.PAUSED:
                raise ReindexNotPausedError(run.status)
            _files, size = await self._repos.files.missing_bytes(
                store.id, run.to_index_version, besides_failures_of=run.id if request.skip_failed_files else None
            )
            model = run.to_embedding_model
        await payments.admit(model, text_bytes=size)
        with refusing_a_deleted_caller():
            async with self._uow:
                _store, run = await self._locked(caller, store_id, reindex_id)
                run = await resume_reindex(
                    self._repos,
                    run,
                    payer=_payer(caller),
                    now=_now(),
                    skip_failed_files=request.skip_failed_files,
                )
                return await self._shown(run)

    async def cancel(self, caller: StoreCaller, store_id: str, reindex_id: str) -> VectorStoreReindexObject:
        async with self._uow:
            store, run = await self._locked(caller, store_id, reindex_id)
            now = _now()
            run = await cancel_reindex(self._repos, store, run, now=now, late_until=self._late_until(now))
            return await self._shown(run)

    async def delete_old_index(self, caller: StoreCaller, store_id: str, reindex_id: str) -> VectorStoreReindexObject:
        """Answers without reaching the database: a worker drops the collection afterwards."""
        async with self._uow:
            store, run = await self._locked(caller, store_id, reindex_id)
            if run.status != VectorStoreReindexStatus.COMPLETED:
                raise ReindexNotCompletedError(run.status)
            if run.old_index_removed_at is None:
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

    async def _shown(self, run: VectorStoreReindex) -> VectorStoreReindexObject:
        return VectorStoreReindexObject.of(run, counts=(await self._counts([run]))[run.id])

    async def _counts(self, runs: Collection[VectorStoreReindex]) -> dict[str, FileCounts]:
        """An active run counts every file the store has to bring over, queued yet or not; one that ended, the files
        it took up.
        """
        files = self._repos.files
        tallies = await self._repos.jobs.reindex_tallies([run.id for run in runs if run.status not in ACTIVE_REINDEX])
        counts: dict[str, FileCounts] = {}
        for run in runs:
            tally = tallies.get(run.id)
            if tally is None:
                total = await files.count_completed(run.vector_store_id)
                missing = await files.count_missing(run.vector_store_id, run.to_index_version)
                failed, _unwaived = await files.count_failed(run.vector_store_id, run.to_index_version, run.id)
                counts[run.id] = FileCounts(
                    in_progress=missing - failed, completed=total - missing, failed=failed, total=total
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

    async def _search_access(self, store: VectorStore, target: str | None) -> SearchAccess | None:
        if target is None:
            return None
        keys = [
            key
            for key in await self._keys.models_of_keys_holding(store.workspace_id, SEARCH_SCOPES)
            if store.visibility == VectorStoreVisibility.WORKSPACE or key.user_id == store.created_by
        ]
        without = sum(not is_model_allowed(key.allowed_models, target) for key in keys)
        return SearchAccess(active_keys=len(keys), keys_without_model=without)

    def _late_until(self, now: datetime) -> datetime:
        return now + late_writes_window(self._config)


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
