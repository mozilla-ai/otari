"""Moving a store to another embedding model while it stays searchable.

One job steers each run: it prepares the next index, queues the store's files a few at a time, moves the store once
none is missing, and drops the old index later. The files themselves are jobs of their own, done by the workers that
ingest uploads: each reads the passages back from the index that serves them, embeds them again and publishes them in
the next index. A search never sees any of it before the store's row changes.
"""

import asyncio
import hashlib
import json
import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from functools import partial

from any_vector import AnyVector, AnyVectorError, NotFoundError, Point, Record
from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.vector_stores import (
    ACTIVE_REINDEX,
    LONGEST_CLOSING,
    VectorStore,
    VectorStoreFileStatus,
    VectorStoreJobKind,
    VectorStoreJobStatus,
    VectorStoreReindex,
    VectorStoreReindexReason,
    VectorStoreReindexStatus,
)
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.services.files import FileScope
from gateway.services.vector_stores._chunking import Chunk, count_tokens
from gateway.services.vector_stores._database import (
    FILE_ID_KEY,
    GENERATION_KEY,
    OPERATION_SECONDS,
    ResolvedDatabase,
    VectorDatabaseOpener,
    opened,
    region_of,
)
from gateway.services.vector_stores._idle import work_queued
from gateway.services.vector_stores._ingestion import (
    _MAX_SPLIT_DEPTH,
    _PERMANENT_DATABASE_ERRORS,
    ActingKey,
    CollectionMissingError,
    DatabaseBusyError,
    Embedder,
    EmbeddingInputTooLongError,
    EmbeddingTargetMovedError,
    FilesOpener,
    IngestionRateLimitedError,
    IngestionRefusedError,
    IngestionRetryableError,
    TextRefusedError,
    UnitsOfWork,
    VectorStoreIngestion,
    _backoff,
    _being_stopped,
    _check_vectors,
    _chunk_sizes,
    _Claim,
    _collection_missing,
    _detachable,
    _fitting,
    _IndexMoved,
    _is_finite,
    _Lost,
    _now,
    _Piece,
    _settled,
    _Source,
    _stopped,
    _storable_attributes,
    _Target,
    safe_text_limit,
)
from gateway.services.vector_stores._reindexes import NO_NEXT_INDEX, ReindexPayer, abandon_reindex, model_of
from gateway.services.vector_stores._removals import (
    collections_by_version,
    late_writes_window,
    stage_chunks_removal,
    stage_index_removal,
)

# Files of one run that wait at once: every one of them sits in the index the claim query scans.
_MAX_WAITING = 200
# The most tokens the API lets a passage have.
_LONGEST_PASSAGE = 4096
# A run this close to the end holds back the store's uploads, or a steady stream of them would never let it end.
_CLOSING_FILES = 20
_CLOSE_AGAIN_AFTER = timedelta(minutes=10)
# Failures past which a run stops early rather than fail the rest one by one, if they are also over one file in ten.
_MANY_FAILURES = 20
_STEP_EVERY = timedelta(seconds=5)
# A paused run's job is woken by whoever resumes it.
_PARKED = timedelta(days=1)
# An instance of an earlier version can end an upload in the index the store just left.
_CATCH_UP_EVERY = timedelta(minutes=1)
_CATCH_UP_CLOSELY_FOR = timedelta(minutes=30)
_CATCH_UP_LATER_EVERY = timedelta(hours=1)
_RATE_LIMIT_WAIT = timedelta(minutes=1)
# Some providers answer a spent quota as a rate limit, which no wait ends.
_LONGEST_RATE_LIMITED = timedelta(hours=1)
# A run that ended has nobody to resume it, so a file it still has to bring over is tried again every so often, and
# left out after a day of it.
_LATE_FILE_WAIT = timedelta(hours=1)
_LATE_FILE_FOR = timedelta(days=1)
# How often a file out of tries is compared again after its worker died.
_COMPARISONS_CUT_SHORT = 2
# Other files whose text the model is tried on before it is held to be down.
_OTHERS_TRIED = 3
# Times a sample text is sent before a failure that does not name its length is believed.
_UNCLEAR_TRIES = 3
# How long a file of a run waits, while uploads keep coming, before one goes ahead of them.
_LONGEST_STARVED = timedelta(minutes=10)
# With their vectors, so that the longest PostgreSQL takes fit in the 16 MiB it may answer a call with.
_READ_BATCH = 100
# One in so many of a sample text's words, at its end, tells two samples apart.
_SAMPLE_END = 32
_SAME_TEXT_GAP = 1e-6
_WORDS = "river stone garden window market letter winter bridge silver planet"
_OTHER_WORDS = "engine violin pepper"

REINDEXED_FILES = Counter(
    "gateway_vector_store_reindexed_files",
    "Files a worker finished bringing to another index of their store, by outcome: completed, failed, retried, or "
    "cancelled",
    ["outcome"],
    registry=REGISTRY,
)

_WHY = {
    VectorStoreReindexReason.API_KEY: "The API key that pays for this re-index can no longer act for it. Resume it "
    "with another key.",
    VectorStoreReindexReason.BUDGET: "A budget that applies to the API key is spent, or its balance is too low. Raise "
    "it, then resume.",
    VectorStoreReindexReason.ACCESS: "The access rules of the workspace or of a provider refused the embedding calls.",
    VectorStoreReindexReason.EMBEDDING_MODEL: "The embedding model to move to cannot be used at the moment. Check that "
    "it is configured and answers, then resume.",
    VectorStoreReindexReason.EMBEDDING_DIMENSION: "The embedding model to move to answers with vectors of another size "
    "than its index holds.",
    VectorStoreReindexReason.VECTOR_DATABASE: "The vector database refused the index to move to, or could not be "
    "reached. Check its connection and its free space, then resume.",
    VectorStoreReindexReason.FILES_FAILED: "Some files could not be brought over. Resume to try them again, or resume "
    "without them.",
    VectorStoreReindexReason.UNEXPECTED: "The re-index stopped on an unexpected problem. Resume to try again.",
}


class _CannotMove(Exception):
    """No resume could help: the target itself does not work."""

    def __init__(self, reason: VectorStoreReindexReason, message: str) -> None:
        super().__init__(message)
        self.reason = reason
        self.message = message


class ReindexSlots:
    """One per process. Files of a re-index leave a slot free for uploads wherever there are two or more."""

    def __init__(self, concurrency: int) -> None:
        self._most = max(1, concurrency - 1)
        self._alone = concurrency == 1
        self._running = 0
        self._went_first = False

    @property
    def free(self) -> bool:
        return self._running < self._most

    @property
    def may_go_first(self) -> bool:
        """With one slot, never twice before an upload has gone."""
        return self._running == 0 and not (self._alone and self._went_first)

    def upload_taken(self) -> None:
        self._went_first = False

    def __enter__(self) -> None:
        self._running += 1

    def __exit__(self, *_exc: object) -> None:
        self._running -= 1
        self._went_first = True


@dataclass(frozen=True)
class _Stored:
    """Passages read back from an index, by ordinal; one cut in parts for its model stays cut."""

    passages: Sequence[Sequence[_Piece]]
    fingerprint: str
    filename: str | None
    usage_bytes: int

    @property
    def count(self) -> int:
        return len(self.passages)

    async def pieces(self, start: int, end: int) -> list[_Piece]:
        return [piece for passage in self.passages[start:end] for piece in passage]


class _SampleGone(Exception):
    """The file whose text was to be sent left the store meanwhile."""


@dataclass(frozen=True)
class _Sample:
    file_id: str
    generation: uuid.UUID
    index_version: int
    pieces: list[_Piece]


@dataclass
class _CopyTarget(_Target):
    payer: ReindexPayer = field(default_factory=lambda: ReindexPayer(None, None))
    attached_by: str | None = None
    usage_as_ingested: int = 0
    # The collections serving the file, newest first, with the ordinal and id of its chunks in each.
    held_in: list[tuple[str, list[tuple[int, str]]]] = field(default_factory=list)
    # Another file's text being sent in place of this one's.
    lent_by: _Sample | None = None


class _FileCopies(VectorStoreIngestion):
    """Brings one file of a run to the run's index, as ingestion would but from the text already stored."""

    _KIND = VectorStoreJobKind.REINDEX_FILE
    _OUTCOMES = REINDEXED_FILES

    @staticmethod
    def _uses(store: VectorStore, target: _Target) -> bool:
        return target.index_version in (store.next_index_version, store.index_version)

    async def _target(self, claim: _Claim) -> _Target | None:
        assert claim.reindex_id is not None
        async with self._tx() as repos:
            store, row, job = await self._hold(repos, claim)
            run = await repos.reindexes.by_id(claim.reindex_id)
            if job is None or store is None or row is None or run is None:
                raise _Lost
            version = run.to_index_version
            served = await repos.files.served_by_index(row)
            if (
                row.status != VectorStoreFileStatus.COMPLETED
                or version in served
                or version not in (store.next_index_version, store.index_version)
            ):
                await self._settle(
                    repos, claim, {"status": VectorStoreJobStatus.SUCCEEDED, "updated_at": self._clock()}
                )
                return None
            assert run.to_embedding_target is not None
            max_tokens, overlap_tokens = _chunk_sizes(row.chunking_strategy)
            names = await collections_by_version(repos, store.id)
            held_in = [
                (
                    names[index],
                    await repos.chunks.in_order(store.id, row.file_id, generation),
                )
                for index, generation in sorted(served.items(), reverse=True)
            ]
            return _CopyTarget(
                workspace_id=store.workspace_id,
                database=await self._database_of(repos, store),
                collection=run.to_collection,
                collection_created=True,
                model=run.to_embedding_target,
                model_name=run.to_embedding_model,
                dimension=run.to_embedding_dimension,
                index_version=version,
                attributes=_storable_attributes(row.attributes),
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                generation=claim.generation,
                country=run.client_country,
                text_limit=run.to_text_limit,
                requested_dimension=run.to_embedding_dimension if run.to_dimension_requested else None,
                pinned=True,
                payer=_payer_of(run),
                attached_by=row.attached_by,
                usage_as_ingested=row.usage_bytes,
                held_in=held_in,
            )

    async def _ingest(self, claim: _Claim, target: _Target, *, ends: float | None = None) -> None:
        assert isinstance(target, _CopyTarget)
        payer = target.payer
        acting = target.acting = await self._embedder.identify(payer.api_key_id, target.workspace_id, payer.user_id)
        await self._pin_model(target)
        source = await self._passages(claim, target)
        await self._bring_in(claim, target, source, ends=ends)
        await self._embedder.confirm(acting)
        await self._publish(claim, target, source)

    async def _passages(self, claim: _Claim, target: _CopyTarget) -> _Source:
        """All of them before any is embedded, so a passage the database lost costs nothing."""
        for collection, chunks in target.held_in:
            stored = await self._read_back(claim, target, collection, chunks)
            if stored is not None:
                return stored
        logger.warning(
            "The text of file %s is missing from the database of vector store %s; reading the file again",
            claim.file_id,
            claim.store_id,
        )
        if target.attached_by is None:
            raise IngestionRefusedError(
                "invalid_file", "The file's text is missing from the vector database, and whoever attached it is gone."
            )
        cut = await self._cut(claim, target, FileScope(target.attached_by, target.workspace_id))
        return replace(cut, fingerprint=_content_of([_Piece.whole(chunk) for chunk in cut.chunks]))

    async def _read_back(
        self, claim: _Claim, target: _CopyTarget, collection: str, chunks: Sequence[tuple[int, str]]
    ) -> _Stored | None:
        """None when any of it is missing."""
        await self._still_current(claim, target)
        ordinals = {chunk_id: ordinal for ordinal, chunk_id in chunks}
        ids = list(ordinals)
        # Never the records themselves: with their vectors, those of a long file would fill the worker's memory.
        passages: dict[int, list[_Piece]] = {}
        filename: str | None = None
        for start in range(0, len(ids), _READ_BATCH):
            try:
                async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                    read = await client.fetch(collection, ids[start : start + _READ_BATCH])
            except NotFoundError:
                return None
            except (AnyVectorError, ValueError, TimeoutError) as exc:
                raise self._database_failure(exc) from None
            found = {record.id: record for record in read if record.text}
            for chunk_id in ids[start : start + _READ_BATCH]:
                if (record := found.get(chunk_id)) is None:
                    return None
                passages.setdefault(ordinals[chunk_id], []).append(_piece_of(ordinals[chunk_id], record))
                named = record.metadata.get("filename")
                filename = named if isinstance(named, str) else filename
        if not passages or sorted(passages) != list(range(len(passages))):
            return None
        in_order = [sorted(passages[ordinal], key=lambda piece: piece.part) for ordinal in range(len(passages))]
        return _Stored(
            in_order,
            _content_of([piece for passage in in_order for piece in passage]),
            filename,
            target.usage_as_ingested,
        )

    async def _may_spend(self, claim: _Claim, target: _Target) -> None:
        """Not once the run is paused or another key pays for it. What was paid for is still written."""
        assert isinstance(target, _CopyTarget) and claim.reindex_id is not None
        await self._still_current(claim, target)
        async with self._tx() as repos:
            run = await repos.reindexes.by_id(claim.reindex_id)
        if (
            run is None
            or run.status not in (VectorStoreReindexStatus.IN_PROGRESS, VectorStoreReindexStatus.COMPLETED)
            or _payer_of(run) != target.payer
        ):
            raise _IndexMoved
        if (lent := target.lent_by) is not None:
            async with self._tx() as repos:
                if not await repos.files.serves(claim.store_id, lent.index_version, lent.file_id, lent.generation):
                    raise _SampleGone

    async def _publish(self, claim: _Claim, target: _CopyTarget, source: _Source) -> None:
        async with self._tx() as repos:
            _store, row, _job = await self._held(repos, claim, target)
            await repos.files.publish(
                row,
                index_version=target.index_version,
                generation=target.generation,
                chunk_count=source.count,
                usage_bytes=source.usage_bytes,
            )
            await self._settle(
                repos,
                claim,
                {"status": VectorStoreJobStatus.SUCCEEDED, "last_error": None, "updated_at": self._clock()},
            )
            superseded = await repos.chunks.written(
                claim.store_id,
                claim.file_id,
                besides=await repos.files.served_generations(claim.store_id, claim.file_id),
                index_version=target.index_version,
            )
        self._OUTCOMES.labels(outcome="completed").inc()
        if superseded:
            await self._delete_chunks(claim, target, superseded)

    async def _refused(self, claim: _Claim, target: _Target | None, exc: IngestionRefusedError) -> None:
        if isinstance(exc, _ModelDownError):
            status = await self._pause_for(
                claim, target, VectorStoreReindexReason.EMBEDDING_MODEL, error=exc.for_the_run
            )
            if status == VectorStoreReindexStatus.COMPLETED:
                await self._wait_or_leave_out(claim, target, exc.message)
            else:
                await self._hand_back(claim, exc.message)
            return
        if isinstance(exc, TextRefusedError) and isinstance(target, _CopyTarget):
            await self._leave_out_if_others_pass(claim, target, exc.message, code=exc.code)
            return
        if exc.reason is None:
            await self._leave_out(claim, target, exc.message, code=exc.code)
            return
        if isinstance(exc, CollectionMissingError) and await self._end(claim):
            return
        status = await self._pause_for(claim, target, exc.reason, error=exc.for_the_run)
        if status == VectorStoreReindexStatus.COMPLETED:
            await self._wait_or_leave_out(claim, target, exc.message)
            return
        await self._hand_back(claim, exc.message)

    async def _retry_or_fail(self, claim: _Claim, target: _Target | None, exc: IngestionRetryableError) -> None:
        assert claim.reindex_id is not None
        if isinstance(exc, IngestionRateLimitedError):
            if await self._late_too_long(claim):
                await self._leave_out(claim, target, exc.message)
                return
            await self._hold_back(claim, target, progressed=target is not None and bool(target.written))
            await self._hand_back(claim)
            return
        if isinstance(exc, DatabaseBusyError):
            if await self._late_too_long(claim):
                await self._leave_out(claim, target, exc.message)
                return
            await self._start_over_later(claim, target, exc.message, wait=_backoff(1))
            return
        if target is not None and target.advanced:
            await self._start_over_later(claim, target, exc.message, wait=_backoff(1))
            return
        if await self._spent(claim) < self._limits.max_attempts:
            await self._try_later(claim, target, exc.message)
            return
        if isinstance(target, _CopyTarget):
            await self._leave_out_if_others_pass(claim, target, exc.message)
        else:
            # Without a target nothing of the file was looked at: this deployment's own database or settings failed.
            await self._refused(
                claim,
                target,
                IngestionRefusedError(
                    "server_error", exc.message, reason=exc.reason or VectorStoreReindexReason.UNEXPECTED
                ),
            )

    async def _late_too_long(self, claim: _Claim) -> bool:
        """Whether this file of a run that ended was tried for long enough."""
        assert claim.reindex_id is not None
        async with self._tx() as repos:
            run = await repos.reindexes.by_id(claim.reindex_id)
            job = await repos.jobs.get(claim.job_id)
        if run is None or job is None or run.status != VectorStoreReindexStatus.COMPLETED:
            return False
        return run.old_index_removed_at is not None or self._clock() - job.created_at >= _LATE_FILE_FOR

    async def _wait_or_leave_out(self, claim: _Claim, target: _Target | None, message: str) -> None:
        """For a file of a run that ended, which nobody can resume."""
        if await self._late_too_long(claim):
            await self._leave_out(claim, target, message)
        else:
            await self._start_over_later(claim, target, message, wait=_LATE_FILE_WAIT)

    async def _leave_out_if_others_pass(
        self, claim: _Claim, target: _CopyTarget, message: str, *, code: str = "server_error"
    ) -> None:
        """Only a real text of another file, embedded now, says that the file is what is wrong."""
        try:
            if await self._spent(claim) > self._limits.max_attempts + _COMPARISONS_CUT_SHORT:
                # Its worker died in the comparison each time, and each one is billed.
                down: IngestionRefusedError | IngestionRetryableError | None = _model_down(
                    claim, message, "Comparing it with other files never finished."
                )
            else:
                async with asyncio.timeout(self._limits.job_timeout):
                    down = await self._outage(claim, target, message)
        except TimeoutError:
            down = _model_down(claim, message, "Comparing it with other files took too long.")
        except _Lost:
            await self._on_lost(claim, target)
            return
        except _IndexMoved:
            await self._hand_back(claim)
            return
        except Exception:
            logger.exception("Comparing file %s of a re-index with other files failed", claim.file_id)
            down = _model_down(claim, message, "Comparing it with other files failed unexpectedly.")
        if isinstance(down, IngestionRetryableError):
            await self._retry_or_fail(claim, target, down)
        elif down is not None:
            await self._refused(claim, target, down)
        else:
            await self._leave_out(claim, target, message, code=code)

    async def _outage(
        self, claim: _Claim, target: _CopyTarget, message: str
    ) -> IngestionRefusedError | IngestionRetryableError | None:
        """What fails for every file and not this one alone. The new index is given a point of no generation a search
        reads, which goes at once. The model is given text of other files as this file's own would be, and is down
        unless it answers one of them.
        """
        assert target.dimension is not None
        await self._may_spend(claim, target)
        probe = str(uuid.uuid4())
        point = Point(
            id=probe,
            vector=[1.0, *[0.0] * (target.dimension - 1)],
            text=_WORDS,
            metadata={FILE_ID_KEY: claim.file_id, GENERATION_KEY: probe},
        )
        try:
            async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                await client.upsert(target.collection, [point])
                await client.delete(target.collection, [probe])
        except NotFoundError:
            return _collection_missing()
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            logger.warning("The database of a re-index is down: %s", type(exc).__name__)
            return _down(VectorStoreReindexReason.VECTOR_DATABASE)

        payer = target.payer
        try:
            samples = await self._text_of_others(claim, target)
            target.acting = await self._embedder.identify(payer.api_key_id, target.workspace_id, payer.user_id)
        except (IngestionRefusedError, DatabaseBusyError) as exc:
            return exc
        except IngestionRetryableError:
            return _down(VectorStoreReindexReason.VECTOR_DATABASE)
        tried = False
        for sample in samples:
            target.lent_by = sample
            try:
                await asyncio.to_thread(_check_vectors, target, await self._embed(claim, target, sample.pieces))
            except _SampleGone:
                continue
            except IngestionRateLimitedError as exc:
                return exc
            except IngestionRefusedError as exc:
                if exc.reason not in (None, VectorStoreReindexReason.EMBEDDING_MODEL):
                    return exc
            except IngestionRetryableError:
                pass
            except (_Lost, _IndexMoved):
                raise
            except asyncio.CancelledError:
                if _being_stopped():
                    raise
                logger.warning("Trying the model of a re-index on another file was interrupted by a cancelled step")
            except Exception:
                logger.exception("Trying the model of a re-index on another file failed")
            else:
                return None
            finally:
                target.lent_by = None
            tried = True
        return _model_down(
            claim,
            message,
            "The other files it was compared with failed too."
            if tried
            else "No other file was available to compare it with.",
        )

    async def _text_of_others(self, claim: _Claim, target: _CopyTarget) -> list[_Sample]:
        """One call's worth of each of a few files the new index has, which the model is known to take; of files the
        store still serves from its old one, while the new index has none.
        """
        most = min(self._limits.batch, _READ_BATCH)
        async with self._tx() as repos:
            store = await repos.stores.by_id(claim.store_id)
            if store is None:
                return []
            version, besides = target.index_version, claim.file_id
            others = await repos.files.largest_served(store.id, version, besides=besides, limit=_OTHERS_TRIED)
            if not others:
                version = store.index_version
                others = await repos.files.largest_served(store.id, version, besides=besides, limit=_OTHERS_TRIED)
            collection = (await collections_by_version(repos, store.id))[version]
            chunks = [(await repos.chunks.in_order(store.id, *other))[:most] for other in others]
        samples = []
        for (file_id, generation), wanted in zip(others, chunks, strict=True):
            ordinals = {chunk_id: ordinal for ordinal, chunk_id in wanted}
            try:
                async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                    read = await client.fetch(collection, list(ordinals))
                pieces = _fitting(target, [_piece_of(ordinals[record.id], record) for record in read if record.text])
            except (NotFoundError, IngestionRefusedError):
                continue
            except (AnyVectorError, ValueError, TimeoutError) as exc:
                raise self._database_failure(exc) from None
            if pieces:
                samples.append(_Sample(file_id, generation, version, pieces[:most]))
        return samples

    async def _end(self, claim: _Claim) -> bool:
        """Fail the run, whose new index is gone. False for one that ended: the store uses that index."""
        now = self._clock()
        try:
            async with self._tx() as repos:
                store, run = await _led(repos, claim, moving=True)
                return await _fail(
                    repos, store, run, _index_gone(run), now=now, late_until=now + late_writes_window(self._config)
                )
        except _Lost:
            return False

    async def _hold_back(self, claim: _Claim, target: _Target | None, *, progressed: bool) -> None:
        """The whole run waits, and pauses once it has done nothing but wait for an hour."""
        async with self._tx() as repos:
            try:
                _store, run = await _led(repos, claim)
            except _Lost:
                return
            if _outdated(target, run):
                return
            now = self._clock()
            since = run.rate_limited_since
            if since is None or progressed or await repos.jobs.any_done_since(run.id, since):
                since = now
            if run.status == VectorStoreReindexStatus.IN_PROGRESS and now - since >= _LONGEST_RATE_LIMITED:
                await _pause(repos, run, VectorStoreReindexReason.EMBEDDING_MODEL, now=now)
                return
            await repos.reindexes.change(run, {"wait_until": now + _RATE_LIMIT_WAIT, "rate_limited_since": since})

    async def _start_over_later(self, claim: _Claim, target: _Target | None, message: str, *, wait: timedelta) -> None:
        """With all its tries again, and what it wrote kept."""
        now = self._clock()
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is not None:
                values = _queued_again(now + wait, now)
                await self._settle(
                    repos, claim, values | {"uncounted_attempts": claim.attempt, "last_error": message[:1024]}
                )
        if job is None:
            await self._on_lost(claim, target)
            return
        self._OUTCOMES.labels(outcome="retried").inc()

    async def _pause_for(
        self, claim: _Claim, target: _Target | None, reason: VectorStoreReindexReason, *, error: str | None = None
    ) -> str | None:
        """The run's status as it was, None when another worker has the file. A file still held to the key a resume
        replaced says nothing of the new one.
        """
        async with self._tx() as repos:
            try:
                _store, run = await _led(repos, claim)
            except _Lost:
                return None
            status = run.status
            if status == VectorStoreReindexStatus.IN_PROGRESS and not _outdated(target, run):
                await _pause(repos, run, reason, now=self._clock(), error=error)
            return status

    async def _leave_out(
        self, claim: _Claim, target: _Target | None, message: str, *, code: str = "server_error"
    ) -> None:
        """The file stays searchable in the index it is in, and the run counts it as failed. What was written for it
        is kept, for a resume that tries it again.
        """
        assert claim.reindex_id is not None
        async with self._tx() as repos:
            await repos.stores.by_id_held(claim.store_id)
            run = await repos.reindexes.locked(claim.reindex_id)
            _store, _row, job = await self._hold(repos, claim)
            now = self._clock()
            if job is not None:
                await self._settle(
                    repos,
                    claim,
                    {
                        "status": VectorStoreJobStatus.FAILED,
                        "last_error_code": code,
                        "last_error": message[:1024],
                        "failed_after_pauses": None if run is None else run.pauses,
                        "updated_at": now,
                    },
                )
                if run is not None and run.status == VectorStoreReindexStatus.COMPLETED:
                    await repos.jobs.wake_reindex(run.id, now)
        if job is None:
            await self._on_lost(claim, target)
            return
        self._OUTCOMES.labels(outcome="failed").inc()
        logger.warning(
            "File %s of vector store %s could not be brought to its next index: %s",
            claim.file_id,
            claim.store_id,
            message,
        )


@dataclass(frozen=True)
class _Step:
    job_id: uuid.UUID
    attempt: int
    spent: int
    store_id: str
    reindex_id: str


class VectorStoreReindexing(VectorStoreIngestion):
    """The worker: uploads first, then files of re-indexes. ``steer_once`` moves the runs along."""

    def __init__(
        self,
        *,
        units: UnitsOfWork,
        files: FilesOpener,
        embedder: Embedder,
        databases: VectorDatabaseOpener,
        config: GatewayConfig,
        worker: str,
        clock: Callable[[], datetime] = _now,
        slots: ReindexSlots | None = None,
    ) -> None:
        super().__init__(
            units=units,
            files=files,
            embedder=embedder,
            databases=databases,
            config=config,
            worker=worker,
            clock=clock,
        )
        self._slots = slots or ReindexSlots(config.vector_store_ingestion_concurrency)
        self._copies = _FileCopies(
            units=units,
            files=files,
            embedder=embedder,
            databases=databases,
            config=config,
            worker=worker,
            clock=clock,
        )
        self._kept_for = timedelta(days=config.vector_store_reindex_kept_index_days)

    async def run_once(self) -> bool:
        if self._slots.may_go_first and await self._starved() and await self._copy_one():
            return True
        if await super().run_once():
            self._slots.upload_taken()
            return True
        return await self._copy_one()

    async def _copy_one(self) -> bool:
        if not self._slots.free:
            return False
        with self._slots:
            return await self._copies.run_once()

    async def _starved(self) -> bool:
        now = self._clock()
        async with self._tx() as repos:
            since = await repos.jobs.ready_since(
                now=now, lease=self._limits.lease, kind=VectorStoreJobKind.REINDEX_FILE
            )
        return since is not None and since <= now - _LONGEST_STARVED

    async def any_moving(self) -> bool:
        async with self._tx() as repos:
            return await repos.reindexes.any_moving()

    async def steer_once(self) -> bool:
        """Take one step of the run due longest; whether there was one."""
        now = self._clock()
        stale = now - self._limits.lease
        kind = VectorStoreJobKind.REINDEX_STORE
        async with self._tx() as repos:
            ready = await repos.jobs.any_ready(now=now, lease_expired_before=stale, kind=kind)
        if not ready:
            return False
        async with self._tx() as repos:
            job = await repos.jobs.claim_next(worker=self._worker, now=now, lease_expired_before=stale, kind=kind)
            if job is None:
                return False
            assert job.reindex_id is not None
            step = _Step(
                job.id, job.attempts, job.attempts - job.uncounted_attempts, job.vector_store_id, job.reindex_id
            )
        beat = asyncio.create_task(self._heartbeat(step))
        try:
            await self._take(step)
        except asyncio.CancelledError:
            if _being_stopped():
                beat.cancel()
                await self._release(step)
            raise
        finally:
            await _stopped(beat)
        return True

    async def _take(self, step: _Step) -> None:
        try:
            async with self._tx() as repos:
                run = await repos.reindexes.by_id(step.reindex_id)
            if run is None:
                return
            wait = timedelta(0)
            if run.status == VectorStoreReindexStatus.QUEUED:
                await self._prepare(step, run)
            elif run.status == VectorStoreReindexStatus.IN_PROGRESS:
                wait = await self._advance(step)
            elif run.status == VectorStoreReindexStatus.COMPLETED:
                wait = await self._follow_up(step)
            await _settled(self._rest(step, wait, after=run.status))
        except _Lost:
            return
        except _CannotMove as exc:
            await _settled(self._give_up(step, exc))
        except IngestionRefusedError as exc:
            logger.warning("Re-index %s stopped: %s", step.reindex_id, exc.message)
            await _settled(self._halt(step, exc.reason or VectorStoreReindexReason.UNEXPECTED, error=exc.for_the_run))
        except IngestionRetryableError as exc:
            logger.warning("Re-index %s could not take a step: %s", step.reindex_id, exc.message)
            await _settled(self._again(step, exc.reason or VectorStoreReindexReason.UNEXPECTED))
        except Exception:
            logger.exception("Re-index %s could not take a step", step.reindex_id)
            await _settled(self._again(step, VectorStoreReindexReason.UNEXPECTED))

    async def _rest(self, step: _Step, wait: timedelta, *, after: str) -> None:
        """Queue the next step. The run is locked, so a resume either comes first and is seen here, or finds the job
        queued and wakes it.
        """
        now = self._clock()
        async with self._tx() as repos:
            await repos.stores.by_id_held(step.store_id)
            run = await repos.reindexes.locked(step.reindex_id)
            if run is None:
                return
            over = run.status in (VectorStoreReindexStatus.FAILED, VectorStoreReindexStatus.CANCELLED) or (
                run.old_index_removed_at is not None
            )
            if over:
                values: dict[str, object] = {"status": VectorStoreJobStatus.SUCCEEDED, "updated_at": now}
            else:
                if run.status == VectorStoreReindexStatus.PAUSED:
                    wait = _PARKED
                elif run.status != after:
                    wait = timedelta(0)
                values = _queued_again(now + wait, now) | {"uncounted_attempts": step.attempt}
            await repos.jobs.settle(step.job_id, step.attempt, values)

    async def _halt(self, step: _Step, reason: VectorStoreReindexReason, *, error: str | None = None) -> None:
        async with self._tx() as repos:
            try:
                _store, run = await _led(repos, step)
            except _Lost:
                return
            if run.status in (VectorStoreReindexStatus.QUEUED, VectorStoreReindexStatus.IN_PROGRESS):
                await _pause(repos, run, reason, now=self._clock(), error=error)
        await self._rest(step, timedelta(0), after=VectorStoreReindexStatus.PAUSED)

    async def _again(self, step: _Step, reason: VectorStoreReindexReason) -> None:
        now = self._clock()
        async with self._tx() as repos:
            run = await repos.reindexes.by_id(step.reindex_id)
            waits = run is not None and (
                step.spent < self._limits.max_attempts or run.status == VectorStoreReindexStatus.COMPLETED
            )
            if waits:
                await repos.jobs.settle(step.job_id, step.attempt, _queued_again(now + _backoff(step.spent), now))
        if not waits:
            await self._halt(step, reason)

    async def _give_up(self, step: _Step, why: _CannotMove) -> None:
        now = self._clock()
        async with self._tx() as repos:
            try:
                store, run = await _led(repos, step, moving=True)
            except _Lost:
                return
            await _fail(repos, store, run, why, now=now, late_until=now + late_writes_window(self._config))

    # Preparing

    async def _prepare(self, step: _Step, run: VectorStoreReindex) -> None:
        async with self._tx() as repos:
            store = await repos.stores.by_id_held(step.store_id)
            if store is None or store.removing_at is not None:
                raise _Lost
            # One that cannot be used is found before the model is paid to be measured.
            await self._database_of(repos, store)
            strategies = await repos.files.chunking_strategies(store.id)
            wanted = await model_of(repos, run)
        longest = max(_chunk_sizes(strategy)[0] for strategy in strategies or [{}])
        acting = await self._embedder.identify(run.api_key_id, run.workspace_id, run.user_id)
        model = await self._embedder.resolve(acting, wanted)
        if model is None:
            raise _CannotMove(
                VectorStoreReindexReason.EMBEDDING_MODEL,
                f"The embedding model {wanted} does not resolve on this deployment.",
            )
        limit, dimension = await self._measure(step, run, acting, model, longest)
        collection = run.to_collection
        async with self._tx() as repos:
            # Held while the key is read: whoever changes it either did before, or sees that the index may exist.
            await repos.connections.for_workspace_locked(run.workspace_id)
            store, current = await _led(repos, step)
            if current.status != VectorStoreReindexStatus.QUEUED:
                raise _Lost
            database = await self._database_of(repos, store)
            region = store.collection_region or region_of(database)
            database = replace(database, region=region)
            self._check_fits(store, current, database, model, dimension, _ways_out(run, wanted, model))
            first = not current.to_collection_attempted
            await repos.reindexes.change(current, {"to_collection_attempted": True})
            # Before the index is made: it stays if this run is cancelled, and the next one is to make the same.
            pinned = await _pin_old_index(repos, current, model)
        try:
            async with opened(self._databases, database, deadline=OPERATION_SECONDS) as client:
                await client.create_collection(
                    collection, dimension=dimension, indexed_keys=[FILE_ID_KEY, GENERATION_KEY]
                )
        except _PERMANENT_DATABASE_ERRORS:
            refused = f"The vector database refused an index of {dimension} dimensions."
            if pinned:
                async with self._tx() as repos:
                    _held, current = await _led(repos, step)
                    await _unpin_old_index(repos, current)
            elif run.rolls_back is not None:
                # Made with the store, by its first upload or by an earlier return.
                refused += f" The old index may be for vectors of another size than {model} answers with now."
                refused += _ways_out(run, wanted, model)
            raise _CannotMove(VectorStoreReindexReason.VECTOR_DATABASE, refused) from None
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            failure = self._database_failure(exc)
            if first and isinstance(failure, IngestionRefusedError):
                # Refused, so nothing was made: a paused run does not tie the connection to this key's account.
                async with self._tx() as repos:
                    _held, current = await _led(repos, step)
                    await repos.reindexes.change(current, {"to_collection_attempted": False})
                    if pinned:
                        await _unpin_old_index(repos, current)
            raise failure from None
        async with self._tx() as repos:
            held, current = await _led(repos, step)
            if current.status != VectorStoreReindexStatus.QUEUED:
                raise _Lost
            await repos.stores.change(
                held, {"next_embedding_dimension": dimension, "collection_region": held.collection_region or region}
            )
            await repos.reindexes.change(
                current,
                {
                    "status": VectorStoreReindexStatus.IN_PROGRESS,
                    "to_embedding_target": model,
                    "to_embedding_dimension": dimension,
                    "to_text_limit": limit,
                },
            )
            if current.rolls_back is not None:
                undone = await repos.reindexes.locked(current.rolls_back)
                if undone is not None:
                    # The index is kept if this run is cancelled, and the next one adds to what is in it.
                    await repos.reindexes.change(
                        undone,
                        {
                            "from_embedding_target": model,
                            "from_embedding_dimension": dimension,
                            "from_text_limit": limit,
                        },
                    )
        logger.info(
            "Vector store %s is being re-indexed from %s to %s (%d dimensions, %s)",
            step.store_id,
            run.from_embedding_model,
            model,
            dimension,
            step.reindex_id,
        )

    @staticmethod
    def _check_fits(
        store: VectorStore,
        run: VectorStoreReindex,
        database: ResolvedDatabase,
        model: str,
        dimension: int,
        ways_out: str,
    ) -> None:
        if run.to_dimension_requested and dimension != run.to_embedding_dimension:
            raise _CannotMove(
                VectorStoreReindexReason.EMBEDDING_DIMENSION,
                f"{run.to_embedding_model} answered with {dimension} dimensions, not {run.to_embedding_dimension}."
                + ways_out,
            )
        widest = AnyVector.get_provider_metadata(database.provider).max_dimension
        if dimension > widest:
            raise _CannotMove(
                VectorStoreReindexReason.EMBEDDING_DIMENSION,
                f"{run.to_embedding_model} answers with {dimension} dimensions; the store's database holds at most "
                f"{widest}." + ways_out,
            )
        if (model, dimension) == (store.embedding_target, store.embedding_dimension):
            raise _CannotMove(
                VectorStoreReindexReason.NOTHING_TO_CHANGE,
                "The embedding model to move to is the one the store already uses, under another name.",
            )

    async def _still_queued(self, step: _Step) -> None:
        async with self._tx() as repos:
            run = await repos.reindexes.by_id(step.reindex_id)
            job = await repos.jobs.held(step.job_id, step.attempt)
        if job is None or run is None or run.status != VectorStoreReindexStatus.QUEUED:
            raise _Lost

    async def _measure(
        self, step: _Step, run: VectorStoreReindex, acting: ActingKey, model: str, longest: int
    ) -> tuple[int | None, int]:
        """The most tokens to send in one text, None when any passage fits, and the width of the model's vectors.
        Measured from the longest passage a store can be given and not from its own, since later uploads are held to
        it.

        A provider can ignore the end of a long text and answer as if it had read it, so two texts that differ only
        at their end are compared. The model catalog alone does not settle it: a local server is often set to less
        than its model takes. Only a refusal that names the length, or an end that was ignored, lowers the limit.
        After any other failure the catalog's limit stands, or none.
        """
        known = safe_text_limit(self._embedder.text_limit(model))
        length = _LONGEST_PASSAGE if known is None else min(_LONGEST_PASSAGE, known)
        refused: int | None = None
        while length > 0:
            text, other = _sample(length)
            try:
                vectors = await self._embed_samples(step, run, acting, model, [text, text, other])
            except (IngestionRefusedError, IngestionRetryableError) as exc:
                unclear = exc.reason == VectorStoreReindexReason.EMBEDDING_MODEL and not isinstance(
                    exc, IngestionRateLimitedError
                )
                if not unclear or length <= longest:
                    raise
                if step.spent < min(_UNCLEAR_TRIES, self._limits.max_attempts):
                    raise IngestionRetryableError(exc.message, reason=exc.reason) from None
                # Some servers answer 500 to a long text. The store's own passages are all that has to fit.
                refused, length = None, longest
                continue
            if vectors is not None and _told_apart(*vectors):
                width = len(vectors[0])
                if refused is not None:
                    limit = max(length * 4 // 5, longest if longest <= length else 0)
                elif known is not None and known < _LONGEST_PASSAGE:
                    limit = known
                else:
                    return None, width
                # Halves are not even, so a passage can need more parts than its length says.
                if limit * 2**_MAX_SPLIT_DEPTH * 4 < longest * 5:
                    break
                return limit, width
            refused, length = length, length // 2
            if length < longest < refused:
                length = longest
        raise _CannotMove(
            VectorStoreReindexReason.EMBEDDING_MODEL,
            f"{run.to_embedding_model} takes too little text at once for this store's passages of up to {longest} "
            "tokens.",
        )

    async def _embed_samples(
        self,
        step: _Step,
        run: VectorStoreReindex,
        acting: ActingKey,
        model: str,
        texts: list[str],
    ) -> list[list[float]] | None:
        """None when the model says the texts are too long."""
        try:
            vectors: list[list[float]] = []
            for start in range(0, len(texts), self._limits.batch):
                vectors += await _detachable(
                    self._embedder.embed(
                        acting,
                        model,
                        texts[start : start + self._limits.batch],
                        run.client_country,
                        run.to_embedding_dimension if run.to_dimension_requested else None,
                        before_sending=lambda: self._still_queued(step),
                        billed=partial(self._billed, step.reindex_id),
                    )
                )
        except EmbeddingInputTooLongError:
            return None
        except EmbeddingTargetMovedError:
            raise IngestionRetryableError(
                "The name of the embedding model to move to was pointed elsewhere.",
                reason=VectorStoreReindexReason.EMBEDDING_MODEL,
            ) from None
        except IngestionRefusedError as exc:
            if exc.reason == VectorStoreReindexReason.EMBEDDING_DIMENSION:
                raise _CannotMove(
                    exc.reason,
                    f"{run.to_embedding_model} does not take the embedding_dimension asked for."
                    + _ways_out(run, run.to_embedding_model, model),
                ) from None
            if exc.reason is None:
                raise IngestionRefusedError(
                    exc.code, exc.message, reason=VectorStoreReindexReason.EMBEDDING_MODEL
                ) from None
            raise
        widths = {len(vector) for vector in vectors}
        if (
            len(vectors) != len(texts)
            or len(widths) != 1
            or 0 in widths
            or not all(_is_finite(value) for vector in vectors for value in vector)
            # They would be alike whatever the text, as if its end had been ignored.
            or not all(math.hypot(*vector) for vector in vectors)
        ):
            raise IngestionRetryableError(
                "The embedding model to move to answered with unusable vectors.",
                reason=VectorStoreReindexReason.EMBEDDING_MODEL,
            )
        return vectors

    # Copying, closing, moving

    async def _advance(self, step: _Step) -> timedelta:
        async with self._tx() as repos:
            store, run = await _led(repos, step)
            now = self._clock()
            if run.status != VectorStoreReindexStatus.IN_PROGRESS:
                return timedelta(0)
            tally = await repos.jobs.reindex_tally(run.id)
            left = _unfinished(tally)
            if left <= _MAX_WAITING // 2:
                left += await self._queue_missing(repos, store, run, limit=_MAX_WAITING - left, now=now)
            unwaived, total, accepted = 0, 0, True
            if tally.get(VectorStoreJobStatus.FAILED, 0):
                failed, unwaived = await repos.files.count_failed(store.id, run.to_index_version, run.id)
                total = await repos.files.count_completed(store.id)
                accepted = _accepted(run, failed, unwaived, total)
            if not accepted and (left == 0 or (unwaived > _MANY_FAILURES and unwaived > total // 10)):
                await _pause(repos, run, VectorStoreReindexReason.FILES_FAILED, now=now)
                return timedelta(0)
            if left > 0:
                await _close_or_open(repos, run, left, now)
                return _STEP_EVERY
            database = await self._database_of(repos, store)
            collection = run.to_collection
        try:
            async with opened(self._databases, database, deadline=OPERATION_SECONDS) as client:
                await client.describe_collection(collection)
        except NotFoundError:
            raise _index_gone(run) from None
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            raise self._database_failure(exc) from None
        return timedelta(0) if await self._move(step) else _STEP_EVERY

    @staticmethod
    async def _queue_missing(
        repos: VectorStoreRepositories, store: VectorStore, run: VectorStoreReindex, *, limit: int, now: datetime
    ) -> int:
        file_ids = await repos.files.missing(store.id, run.to_index_version, reindex_id=run.id, limit=limit)
        if file_ids:
            repos.jobs.after_commit(work_queued.raise_)
            await repos.jobs.queue_files(run.id, store.id, store.workspace_id, file_ids, now)
        return len(file_ids)

    async def _move(self, step: _Step) -> bool:
        """The store's row names the new index, and nothing else changes: a search that began before finishes on the
        old one. Locking the store waits for every file being completed in the old index, and what is missing is
        counted after that.
        """
        now = self._clock()
        async with self._tx() as repos:
            run = await repos.reindexes.by_id(step.reindex_id)
            if run is not None:
                # Mostly here, so that little is left to write while uploads wait on the lock.
                await repos.files.record_publications(step.store_id, run.from_index_version)
        async with self._tx() as repos:
            store, run = await _led(repos, step, moving=True)
            if run.status != VectorStoreReindexStatus.IN_PROGRESS:
                return True
            await repos.files.record_publications(store.id, store.index_version)
            tally = await repos.jobs.reindex_tally(run.id)
            missing = await repos.files.count_missing(store.id, run.to_index_version)
            failed, unwaived = await repos.files.count_failed(store.id, run.to_index_version, run.id)
            if _unfinished(tally) or missing > failed:
                return False
            if not _accepted(run, failed, unwaived, await repos.files.count_completed(store.id)):
                return False
            await repos.reindexes.change(
                run,
                {
                    "status": VectorStoreReindexStatus.COMPLETED,
                    "closing_since": None,
                    "completed_at": now,
                    "old_index_kept_until": now + self._kept_for,
                    "from_collection": store.collection_name,
                    "from_embedding_target": store.embedding_target,
                    "from_embedding_dimension": store.embedding_dimension,
                    "from_dimension_requested": store.embedding_dimension_requested,
                    "from_text_limit": store.embedding_text_limit,
                },
            )
            await repos.stores.change(
                store,
                {
                    "index_version": run.to_index_version,
                    "collection_name": run.to_collection,
                    "collection_created": True,
                    "embedding_model": run.to_embedding_model,
                    "embedding_target": run.to_embedding_target,
                    "embedding_dimension": run.to_embedding_dimension,
                    "embedding_dimension_requested": run.to_dimension_requested,
                    "embedding_text_limit": run.to_text_limit,
                    **NO_NEXT_INDEX,
                },
            )
            await repos.jobs.forgive_ingestion(store.id)
            if run.rolls_back is not None:
                await _undo(repos, store, run.rolls_back, now=now)
            left_out = await _show_left_out(
                repos, store, run, now=now, late_until=now + late_writes_window(self._config)
            )
            repos.jobs.after_commit(work_queued.raise_)
        logger.info(
            "Vector store %s now uses %s; %d file(s) were left out (%s)",
            step.store_id,
            run.to_embedding_target,
            left_out,
            step.reindex_id,
        )
        return True

    # Afterwards

    async def _follow_up(self, step: _Step) -> timedelta:
        now = self._clock()
        async with self._tx() as repos:
            store, run = await _led(repos, step, moving=True)
            if run.old_index_removed_at is not None:
                return timedelta(0)
            assert run.old_index_kept_until is not None and run.completed_at is not None
            late_until = now + late_writes_window(self._config)
            over = now >= run.old_index_kept_until
            active = await repos.reindexes.active(store.id)
            going_back = active is not None and active.to_index_version == run.from_index_version
            if over and not going_back:
                await drop_old_index(repos, store, run, now=now, late_until=late_until)
                return timedelta(0)
            if store.index_version == run.to_index_version:
                left = _unfinished(await repos.jobs.reindex_tally(run.id))
                if left < _MAX_WAITING:
                    await self._queue_missing(repos, store, run, limit=_MAX_WAITING - left, now=now)
                if store.next_index_version is None:
                    # Not while another run may still bring them to the index after this one.
                    await _show_left_out(repos, store, run, now=now, late_until=late_until)
            closely = now - run.completed_at < _CATCH_UP_CLOSELY_FOR
            every = _CATCH_UP_EVERY if closely else _CATCH_UP_LATER_EVERY
            return every if over else min(every, run.old_index_kept_until - now)


def _ways_out(run: VectorStoreReindex, wanted: str, model: str) -> str:
    """What to do about a return whose model and old index do not fit. Empty for any other run."""
    if run.rolls_back is None:
        return ""
    if wanted == model:
        return " Re-index the store to the earlier model instead, or delete the old index."
    return (
        f" If {wanted} was pointed at another model since, point it back and go back again. You can also re-index the "
        "store to the earlier model, or delete the old index."
    )


async def _pin_old_index(repos: VectorStoreRepositories, run: VectorStoreReindex, model: str) -> bool:
    """Record what the old index a return is about to make is made with, for the returns after it: a cancel or a crash
    can leave the index. False when that was known, or the run is no return.

    An index whose dimension is known exists already, and the model is not checked against it yet. Its model is only
    recorded once it is, since the two together say that the index can be gone back to as it is.
    """
    undone = None if run.rolls_back is None else await repos.reindexes.locked(run.rolls_back)
    if undone is None or undone.from_embedding_target is not None or undone.from_embedding_dimension is not None:
        return False
    await repos.reindexes.change(undone, {"from_embedding_target": model})
    return True


async def _unpin_old_index(repos: VectorStoreRepositories, run: VectorStoreReindex) -> None:
    """Nothing was made, so the next return may use what the name reaches then. Not called for a run cancelled
    meanwhile: another return may already count on the record.
    """
    undone = None if run.rolls_back is None else await repos.reindexes.locked(run.rolls_back)
    if undone is not None:
        await repos.reindexes.change(undone, {"from_embedding_target": None})


async def _undo(repos: VectorStoreRepositories, store: VectorStore, reindex_id: str, *, now: datetime) -> None:
    """The store is back on the index this run left: the run leaves none any more, brings no more files, and the ones
    it left out are searchable again. The caller locks the store.
    """
    undone = await repos.reindexes.locked(reindex_id)
    if undone is not None:
        await repos.reindexes.change(undone, {"old_index_kept_until": None})
        await repos.jobs.cancel_reindex(undone.id, now)
    await repos.jobs.restore_ingestion(store.id, await repos.files.restore(store.id, store.index_version))


async def drop_old_index(
    repos: VectorStoreRepositories, store: VectorStore, run: VectorStoreReindex, *, now: datetime, late_until: datetime
) -> None:
    """Have a worker drop the index a completed run left. A file still to be brought over from it is left out first.
    The caller locks the store and the run.
    """
    if store.index_version == run.to_index_version:
        await _show_left_out(repos, store, run, now=now, late_until=late_until, late_too=True)
    await stage_index_removal(
        repos,
        store,
        run.from_index_version,
        run.from_collection,
        # A store's dimension is recorded with its collection.
        created=run.from_embedding_dimension is not None,
        now=now,
        late_until=late_until,
    )
    for kept in await repos.jobs.kept_on(store.id):
        if kept.file_id is None or (kept.checkpoint or {}).get("index_version") != run.from_index_version:
            continue
        row = await repos.files.in_store_locked(store.id, kept.file_id)
        job = await repos.jobs.locked(kept.id)
        if row is None or job is None or job.status != VectorStoreJobStatus.FAILED or job.kept_until is None:
            continue
        # The chunks kept for another try were in that index.
        await repos.jobs.change(job, {"kept_until": None, "checkpoint": {"resumable": True}})
        message = f"{job.last_error or 'Ingestion failed.'} Attach the file again to try once more."
        await repos.files.change(row, {"chunk_count": 0, "usage_bytes": 0, "last_error_message": message[:1024]})
    await repos.reindexes.change(run, {"old_index_removed_at": now})
    logger.info("The old index %s of vector store %s is being deleted", run.from_index_version, store.id)


async def _show_left_out(
    repos: VectorStoreRepositories,
    store: VectorStore,
    run: VectorStoreReindex,
    *,
    now: datetime,
    late_until: datetime,
    late_too: bool = False,
) -> int:
    """The files the run failed to bring over fail in the store that now uses its index, which cannot find them; with
    ``late_too``, so does any it was still to bring over. Attaching one again ingests it. The caller locks the store
    and the run.
    """
    errors = await repos.jobs.reindex_failures(run.id, unfinished_too=late_too)
    left_out = await repos.files.missing_among(store.id, run.to_index_version, None if late_too else list(errors))
    if not left_out:
        return 0
    if late_too:
        await repos.jobs.cancel_reindex(run.id, now)
    why = f"This file was left out when the store moved to {run.to_embedding_model}. Attach it again to ingest it."
    await repos.files.fail(store.id, {file_id: f"{why} {errors.get(file_id) or ''}".strip() for file_id in left_out})
    await repos.jobs.make_resumable(store.id, left_out, why)
    partly = await repos.chunks.in_index(store.id, run.to_index_version, left_out)
    for file_id, chunks in partly.items():
        await stage_chunks_removal(repos, store, file_id, chunks, now=now, late_until=late_until)
    return len(left_out)


async def _led(
    repos: VectorStoreRepositories, by: _Claim | _Step, *, moving: bool = False
) -> tuple[VectorStore, VectorStoreReindex]:
    """The store and the run, locked, for the attempt that may change the run. One that another worker took over
    raises. ``moving`` when the store itself may change.
    """
    assert by.reindex_id is not None
    store = await (repos.stores.by_id_locked if moving else repos.stores.by_id_held)(by.store_id)
    run = await repos.reindexes.locked(by.reindex_id)
    job = await repos.jobs.held(by.job_id, by.attempt)
    if store is None or store.removing_at is not None or run is None or job is None:
        raise _Lost
    return store, run


async def _fail(
    repos: VectorStoreRepositories,
    store: VectorStore,
    run: VectorStoreReindex,
    why: _CannotMove,
    *,
    now: datetime,
    late_until: datetime,
) -> bool:
    """End a run no resume could help. False for one that already ended."""
    if run.status not in ACTIVE_REINDEX:
        return False
    await abandon_reindex(
        repos,
        store,
        run,
        VectorStoreReindexStatus.FAILED,
        now=now,
        late_until=late_until,
        reason=why.reason,
        error=why.message,
    )
    logger.warning("Re-index %s failed: %s", run.id, why.message)
    return True


def _index_gone(run: VectorStoreReindex) -> _CannotMove:
    if run.rolls_back is not None:
        return _CannotMove(
            VectorStoreReindexReason.VECTOR_DATABASE,
            "The index to go back to was deleted from the vector database by something other than Otari. The store "
            "keeps the one it uses. Re-index it to the other model instead.",
        )
    return _CannotMove(
        VectorStoreReindexReason.VECTOR_DATABASE,
        "The new index was deleted from the vector database by something other than Otari. The store still uses its "
        "old one. Start the re-index again.",
    )


class _ModelDownError(IngestionRefusedError):
    """Nothing says whether the file or the model is at fault. ``message`` is the file's own failure."""

    def __init__(self, message: str, for_the_run: str) -> None:
        super().__init__(
            "server_error", message, reason=VectorStoreReindexReason.EMBEDDING_MODEL, for_the_run=for_the_run
        )


def _model_down(claim: _Claim, message: str, compared: str) -> _ModelDownError:
    return _ModelDownError(
        message,
        f"{_WHY[VectorStoreReindexReason.EMBEDDING_MODEL]} File {claim.file_id} failed: {message} {compared} If only "
        "that file is at fault, remove it from the store and resume, or cancel the re-index.",
    )


def _down(reason: VectorStoreReindexReason) -> IngestionRefusedError:
    return IngestionRefusedError("server_error", _WHY[reason], reason=reason)


async def _pause(
    repos: VectorStoreRepositories,
    run: VectorStoreReindex,
    reason: VectorStoreReindexReason,
    *,
    now: datetime,
    error: str | None = None,
) -> None:
    await repos.reindexes.change(
        run,
        {
            "status": VectorStoreReindexStatus.PAUSED,
            "reason": reason,
            "error": (error or _WHY[reason])[:1024],
            "pauses": run.pauses + 1,
            "closing_since": None,
        },
    )
    logger.warning("Re-index %s of vector store %s is paused: %s", run.id, run.vector_store_id, reason)


async def _close_or_open(repos: VectorStoreRepositories, run: VectorStoreReindex, left: int, now: datetime) -> None:
    held_back = run.wait_until is not None and run.wait_until > now
    if run.closing_since is not None:
        if held_back or now - run.closing_since >= LONGEST_CLOSING:
            await repos.reindexes.change(run, {"closing_since": None, "close_after": now + _CLOSE_AGAIN_AFTER})
            logger.info("Re-index %s lets uploads through again and will close later", run.id)
    elif left <= _CLOSING_FILES and not held_back and (run.close_after is None or run.close_after <= now):
        await repos.reindexes.change(run, {"closing_since": now})


def _unfinished(tally: dict[str, int]) -> int:
    return tally.get(VectorStoreJobStatus.QUEUED, 0) + tally.get(VectorStoreJobStatus.RUNNING, 0)


def _accepted(run: VectorStoreReindex, failed: int, unwaived: int, total: int) -> bool:
    return unwaived == 0 or (run.skip_failed_files and failed <= total // 10)


def _queued_again(run_after: datetime, now: datetime) -> dict[str, object]:
    return {
        "status": VectorStoreJobStatus.QUEUED,
        "run_after": run_after,
        "claimed_by": None,
        "heartbeat_at": None,
        "updated_at": now,
    }


def _payer_of(run: VectorStoreReindex) -> ReindexPayer:
    return ReindexPayer(run.api_key_id, run.user_id, run.client_country)


def _outdated(target: _Target | None, run: VectorStoreReindex) -> bool:
    """Whether the copy was sent for a key that a resume has replaced since."""
    return isinstance(target, _CopyTarget) and target.payer != _payer_of(run)


def _content_of(pieces: Sequence[_Piece]) -> str:
    """The same for passages read back and for the file cut again, so a try carries on whichever it reads."""
    content = hashlib.sha256()
    for piece in pieces:
        content.update(json.dumps([piece.chunk.ordinal, piece.part, piece.start, piece.end, piece.text]).encode())
    return content.hexdigest()


def _piece_of(ordinal: int, record: Record) -> _Piece:
    def number(key: str) -> int:
        value = record.metadata.get(key)
        return int(value) if isinstance(value, int | float) else 0

    part = record.metadata.get("chunk_part")
    start, end = number("start_char"), number("end_char")
    chunk = Chunk(ordinal=ordinal, text=record.text, start=start, end=end, tokens=count_tokens(record.text))
    part = part if isinstance(part, str) else ""
    # Cut for the former model and database: the new model's own cuts are counted from here.
    return _Piece(chunk, part, record.text, start, end, len(part))


def _sample(tokens: int) -> tuple[str, str]:
    """Two texts of about ``tokens`` tokens that differ only in their last words."""
    words, others = _WORDS.split(), _OTHER_WORDS.split()
    end = max(1, tokens // _SAMPLE_END)
    same = [words[n * 7 % len(words)] for n in range(tokens - end)]
    return (
        " ".join([*same, *(words[n % len(words)] for n in range(end))]),
        " ".join([*same, *(others[n % len(others)] for n in range(end))]),
    )


def _told_apart(text: Sequence[float], again: Sequence[float], other: Sequence[float]) -> bool:
    """Whether the other text's vector is further off than a provider's answers to one text are from each other."""
    return _gap(text, other) > max(_SAME_TEXT_GAP, 4 * _gap(text, again))


def _gap(one: Sequence[float], other: Sequence[float]) -> float:
    lengths = math.hypot(*one) * math.hypot(*other)
    return 0.0 if lengths == 0 else 1 - math.sumprod(one, other) / lengths


__all__ = ["ReindexSlots", "VectorStoreReindexing", "drop_old_index"]
