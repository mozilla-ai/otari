"""Asking for a store to move to another embedding model, and stopping or resuming that. ``_reindexing`` does the work.

Every function here runs in the caller's Unit of Work, on a store the caller has locked: the store, then the run,
then its files and jobs.
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from gateway.exceptions.vector_stores_exceptions import (
    OldIndexGoneError,
    ReindexInProgressError,
    ReindexNotCompletedError,
    ReindexNotPausedError,
    ReindexOverError,
    ReindexSupersededError,
    ReindexUnnecessaryError,
)
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    VectorStore,
    VectorStoreJobKind,
    VectorStoreReindex,
    VectorStoreReindexReason,
    VectorStoreReindexStatus,
    collection_beside,
)
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.services.vector_stores._idle import work_queued
from gateway.services.vector_stores._removals import stage_index_removal


@dataclass(frozen=True)
class ReindexPayer:
    """Whose key embeds every file of a run."""

    api_key_id: str | None
    user_id: str | None
    client_country: str | None = None


async def already_moving(
    repos: VectorStoreRepositories, store: VectorStore, *, model: str, dimension: int | None
) -> VectorStoreReindex | None:
    """The active run with this target. One with another target, or a target the store already has, is refused."""
    active = await repos.reindexes.active(store.id)
    if active is not None:
        requested = active.to_embedding_dimension if active.to_dimension_requested else None
        if (active.to_embedding_model, requested) == (model, dimension):
            return active
    current = store.embedding_dimension if store.embedding_dimension_requested else None
    if model == store.embedding_model and dimension in (current, store.embedding_dimension):
        raise ReindexUnnecessaryError(model)
    if active is not None:
        raise ReindexInProgressError(active.id, active.to_embedding_model)
    return None


async def start_reindex(
    repos: VectorStoreRepositories,
    store: VectorStore,
    *,
    model: str,
    dimension: int | None,
    payer: ReindexPayer,
    skip_failed_files: bool = False,
    estimated_cost: Decimal | None = None,
) -> VectorStoreReindex:
    """The run already active when it has the same target, so asking twice starts one."""
    active = await already_moving(repos, store, model=model, dimension=dimension)
    if active is not None:
        return active
    # Never one a run had before: a late write to an index that was dropped must not land in another. A downgrade
    # forgets the runs, but not the removals, which drop a collection by its name.
    version = max(store.index_version, await repos.reindexes.highest_version(store.id)) + 1
    named = await repos.leftovers.collections_named(store.id) | await repos.forgotten.collections_named(store.id)

    def collection() -> str:
        return collection_beside(store.collection_name, store.id, store.index_version, version)

    while collection() in named:
        version += 1
    return await _begin(
        repos,
        store,
        payer,
        to_index_version=version,
        to_collection=collection(),
        to_embedding_model=model,
        to_embedding_dimension=dimension,
        to_dimension_requested=dimension is not None,
        skip_failed_files=skip_failed_files,
        estimated_cost=estimated_cost,
    )


async def rolling_back(
    repos: VectorStoreRepositories, store: VectorStore, run: VectorStoreReindex, *, now: datetime
) -> VectorStoreReindex | None:
    """The run that takes, or took, the store back from this one. None when one may start; refused when none may."""
    if run.status != VectorStoreReindexStatus.COMPLETED:
        raise ReindexNotCompletedError(run.status)
    active = await repos.reindexes.active(store.id)
    if active is not None and active.rolls_back == run.id:
        return active
    undone_by = await repos.reindexes.undone_by(run)
    if undone_by is not None and store.index_version == undone_by.to_index_version:
        return undone_by
    if active is not None:
        raise ReindexInProgressError(active.id, active.to_embedding_model)
    if run.old_index_removed_at is not None:
        raise OldIndexGoneError(run.from_embedding_model)
    if run.old_index_kept_until is None or store.index_version != run.to_index_version:
        raise ReindexSupersededError
    if run.old_index_kept_until <= now:
        raise OldIndexGoneError(run.from_embedding_model)
    return None


def old_index_is_made(run: VectorStoreReindex) -> bool:
    """Whether the index this run left is known to exist and to hold what its model answers. A store that never had an
    upload may have an index and no model, and one whose first upload stopped early a model and no index.
    """
    return run.from_embedding_target is not None and run.from_embedding_dimension is not None


async def model_of(repos: VectorStoreRepositories, run: VectorStoreReindex) -> str:
    """What the run embeds with. A name may reach another model by now, or none, so it only counts where nothing says
    what it reached.
    """
    if run.to_embedding_target is None and run.rolls_back is not None:
        undone = await repos.reindexes.by_id(run.rolls_back)
        if undone is not None and undone.from_embedding_target is not None:
            return undone.from_embedding_target
    return run.to_embedding_target or run.to_embedding_model


async def first_built(repos: VectorStoreRepositories, run: VectorStoreReindex) -> VectorStoreReindex | None:
    """For a run that took a store back, the one that built the index it left. Undoing such a run goes forward again,
    to that index, without the files left out of it then.
    """
    return None if run.rolls_back is None else await repos.reindexes.by_id(run.rolls_back)


async def roll_back_reindex(
    repos: VectorStoreRepositories,
    store: VectorStore,
    run: VectorStoreReindex,
    *,
    payer: ReindexPayer,
    now: datetime,
    estimated_cost: Decimal | None = None,
) -> VectorStoreReindex:
    """Take the store back to the index this run left: a run of its own, which first brings that index the files
    added since. The caller locks the run.
    """
    begun = await rolling_back(repos, store, run, now=now)
    if begun is not None:
        return begun
    # Without an index to go back to, one is made, as for any run.
    ready = old_index_is_made(run)
    first = await first_built(repos, run)
    begun = await _begin(
        repos,
        store,
        payer,
        rolls_back=run.id,
        status=VectorStoreReindexStatus.IN_PROGRESS if ready else VectorStoreReindexStatus.QUEUED,
        to_index_version=run.from_index_version,
        to_collection=run.from_collection,
        to_collection_attempted=ready,
        to_embedding_model=run.from_embedding_model,
        to_embedding_target=run.from_embedding_target if ready else None,
        to_embedding_dimension=run.from_embedding_dimension,
        to_dimension_requested=run.from_dimension_requested,
        to_text_limit=run.from_text_limit,
        skip_failed_files=first is not None and first.skip_failed_files,
        estimated_cost=estimated_cost,
    )
    if first is not None:
        failed = list(await repos.jobs.reindex_failures(first.id))
        left_out = await repos.files.missing_among(store.id, begun.to_index_version, failed)
        await repos.jobs.carry_left_out(first.id, begun.id, left_out, now)
    return begun


async def _begin(
    repos: VectorStoreRepositories,
    store: VectorStore,
    payer: ReindexPayer,
    *,
    to_index_version: int,
    to_collection: str,
    to_embedding_model: str,
    to_embedding_target: str | None = None,
    to_embedding_dimension: int | None = None,
    to_dimension_requested: bool = False,
    to_text_limit: int | None = None,
    to_collection_attempted: bool = False,
    status: VectorStoreReindexStatus = VectorStoreReindexStatus.QUEUED,
    rolls_back: str | None = None,
    skip_failed_files: bool = False,
    estimated_cost: Decimal | None = None,
) -> VectorStoreReindex:
    run = await repos.reindexes.add(
        vector_store_id=store.id,
        workspace_id=store.workspace_id,
        api_key_id=payer.api_key_id,
        user_id=payer.user_id,
        client_country=payer.client_country,
        from_index_version=store.index_version,
        from_collection=store.collection_name,
        from_embedding_model=store.embedding_model,
        from_embedding_dimension=store.embedding_dimension,
        rolls_back=rolls_back,
        status=status,
        to_index_version=to_index_version,
        to_collection=to_collection,
        to_collection_attempted=to_collection_attempted,
        to_embedding_model=to_embedding_model,
        to_embedding_target=to_embedding_target,
        to_embedding_dimension=to_embedding_dimension,
        to_dimension_requested=to_dimension_requested,
        to_text_limit=to_text_limit,
        skip_failed_files=skip_failed_files,
        estimated_cost=estimated_cost,
    )
    # An instance of the version before re-indexes drops this index too when it deletes the store.
    await repos.stores.change(
        store,
        {
            "next_index_version": run.to_index_version,
            "next_embedding_model": run.to_embedding_model,
            "next_embedding_dimension": run.to_embedding_dimension,
        },
    )
    repos.jobs.after_commit(work_queued.raise_)
    await repos.jobs.enqueue(
        vector_store_id=store.id,
        workspace_id=store.workspace_id,
        file_id=None,
        kind=VectorStoreJobKind.REINDEX_STORE,
        api_key_id=None,
        user_id=None,
        reindex_id=run.id,
    )
    return run


async def resume_reindex(
    repos: VectorStoreRepositories,
    run: VectorStoreReindex,
    *,
    payer: ReindexPayer,
    now: datetime,
    skip_failed_files: bool = False,
    retry_skipped_files: bool = False,
) -> VectorStoreReindex:
    """``payer`` pays from here on. With ``skip_failed_files`` the files that had failed when the run paused are
    left out too, and any other that failed is tried again. Those an earlier resume left out stay so, unless
    ``retry_skipped_files``. What the start allowed holds throughout. The caller locks the run.
    """
    if run.status != VectorStoreReindexStatus.PAUSED:
        raise ReindexNotPausedError(run.status)
    prepared = run.to_embedding_target is not None
    await repos.reindexes.change(
        run,
        {
            "status": VectorStoreReindexStatus.IN_PROGRESS if prepared else VectorStoreReindexStatus.QUEUED,
            "reason": None,
            "error": None,
            "api_key_id": payer.api_key_id,
            "user_id": payer.user_id,
            "client_country": payer.client_country,
            "wait_until": None,
            "rate_limited_since": None,
            "close_after": None,
        },
    )
    repos.jobs.after_commit(work_queued.raise_)
    if retry_skipped_files:
        # Before the new failures are left out as well, which must not come back with these.
        await repos.jobs.requeue_reindex(run.id, now, waived=True)
    if skip_failed_files:
        await repos.jobs.waive_failures(run.id, before_pause=run.pauses)
    await repos.jobs.requeue_reindex(run.id, now, waived=False)
    await repos.jobs.wake_reindex(run.id, now)
    return run


async def cancel_reindex(
    repos: VectorStoreRepositories, store: VectorStore, run: VectorStoreReindex, *, now: datetime, late_until: datetime
) -> VectorStoreReindex:
    """The caller locks the run. A second cancel finds nothing to do."""
    if run.status == VectorStoreReindexStatus.CANCELLED:
        return run
    if run.status not in ACTIVE_REINDEX:
        raise ReindexOverError(run.status)
    return await abandon_reindex(repos, store, run, VectorStoreReindexStatus.CANCELLED, now=now, late_until=late_until)


async def abandon_reindex(
    repos: VectorStoreRepositories,
    store: VectorStore,
    run: VectorStoreReindex,
    status: VectorStoreReindexStatus,
    *,
    now: datetime,
    late_until: datetime,
    reason: VectorStoreReindexReason | None = None,
    error: str | None = None,
) -> VectorStoreReindex:
    """Stop the run and drop the index it was building. The store keeps the one it has. An index the store was going
    back to stays, for as long as the run that left it keeps it.
    """
    await repos.jobs.cancel_reindex(run.id, now)
    if run.rolls_back is None:
        await stage_index_removal(
            repos,
            store,
            run.to_index_version,
            run.to_collection,
            created=run.to_embedding_target is not None,
            now=now,
            late_until=late_until,
        )
    await repos.stores.change(store, NO_NEXT_INDEX)
    return await repos.reindexes.change(
        run, {"status": status, "reason": reason, "error": error, "closing_since": None, "wait_until": None}
    )


NO_NEXT_INDEX: dict[str, None] = {
    "next_index_version": None,
    "next_embedding_model": None,
    "next_embedding_dimension": None,
}
