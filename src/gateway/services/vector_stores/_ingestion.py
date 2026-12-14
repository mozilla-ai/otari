"""Ingestion: the worker that turns a file attached to a vector store into chunks in the tenant's database.

One queued job per attached file. A worker claims it with a row lock and a
lease, reads the file through the Files domain, extracts its text, cuts it into
chunks, embeds them in batches through the gateway's own embeddings path (billed
to the key that attached the file, as that key's own call would be), and writes
them to the store's collection with ids derived from the file and the chunk's
position, so a retried job overwrites what an earlier try wrote. Otari's rows
record the chunk ids, never their text.

Network calls (the embedding model, the tenant's database, the file store) run
outside every Unit of Work block, so no pooled connection waits on them. Each
batch's chunk ids and the job's checkpoint are written together, under the
job's lock and only while this worker's claim still holds it, so a retry resumes
after the last batch that landed and is not billed for it twice.

A job whose row disappears was cancelled by a delete: its file was removed (the
job goes with it) or its store deleted. The worker stops, and deletes what it
may have written after the delete had cleaned up: the file's chunks, or the
whole collection of a store that is gone.
"""

import asyncio
import re
import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import islice
from typing import Any, Protocol


from any_vector import (
    AnyVectorError,
    Capability,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    NotFoundError,
    Point,
    eq,
)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import FileNotServedError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import NoVectorDatabaseError, VectorDatabaseUnavailableError
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.vector_stores import VectorStoreFileStatus, VectorStoreJobStatus
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.schemas.vector_stores import DEFAULT_CHUNK_OVERLAP_TOKENS, DEFAULT_MAX_CHUNK_SIZE_TOKENS
from gateway.services.file_extractors import extract_text_from_file
from gateway.services.files import FileScope, StagedFile
from gateway.services.vector_stores._chunking import Chunk, chunk_text
from gateway.services.vector_stores._database import (
    ResolvedDatabase,
    VectorDatabaseOpener,
    failure_reason,
    failure_tag,
    operator_database,
    tenant_database,
)

# The metadata key every chunk carries, which a file's deletion filters on (as the routes' FILE_ID_KEY).
_FILE_ID_KEY = "file_id"
# The keys ingestion writes on every chunk, which a file attribute of the same name does not replace.
_RESERVED_KEYS = frozenset({_FILE_ID_KEY, "vector_store_id", "chunk_index", "start_char", "end_char", "filename"})
# What any-vector takes as a metadata key.
_METADATA_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The namespace a chunk id is derived in. Fixed: changing it would orphan every chunk already written.
_CHUNK_NAMESPACE = uuid.UUID("6f1d2f0e-7a3b-4c51-9a55-3b8f0c2d9e41")
# The first wait before a retry and the longest; each retry waits four times the one before.
_FIRST_BACKOFF = timedelta(seconds=15)
_MAX_BACKOFF = timedelta(minutes=15)

INGESTED_FILES = Counter(
    "gateway_vector_store_ingestions",
    "Vector store ingestion jobs a worker finished, by outcome: completed, failed, retried, or cancelled",
    ["outcome"],
    registry=REGISTRY,
)


class IngestionRefusedError(Exception):
    """A refusal retrying cannot change (a budget, a deleted key, an unreadable file). Fails the file now.

    ``code`` is OpenAI's ``last_error.code``; ``message`` is Otari's own words, which the file's caller reads.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class IngestionRetryableError(Exception):
    """A failure that may pass (a rate limit, an outage). Retried with backoff until attempts run out.

    ``message`` is Otari's own words, recorded on the file if this was the last attempt.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class Embedder(Protocol):
    """Makes embeddings the way a caller's own embeddings request makes them: checked, billed and recorded.

    Raises ``IngestionRefusedError`` for a refusal and ``IngestionRetryableError`` for a failure that may pass.
    """

    async def billed_user(self, api_key_id: str | None, workspace_id: uuid.UUID) -> str:
        """The user the key is, once the key is shown able to act in ``workspace_id`` now."""
        ...

    async def embed(self, api_key_id: str, model: str, inputs: list[str]) -> list[list[float]]:
        """One vector per input, in order."""
        ...


class IngestedFiles(Protocol):
    """The Files domain's reads ingestion makes; ``FileService`` is one."""

    async def stored_file(self, file_id: str, scope: FileScope) -> Any: ...

    async def staged_upload(self, file_id: str, scope: FileScope) -> StagedFile | None: ...

    async def read_bytes(self, staged: StagedFile) -> bytes: ...


UnitsOfWork = Callable[[], AbstractAsyncContextManager[UnitOfWork]]
FilesOpener = Callable[[], AbstractAsyncContextManager[IngestedFiles | None]]


@dataclass(frozen=True)
class IngestionLimits:
    """The settings one worker runs under."""

    max_attempts: int
    lease: timedelta
    max_file_bytes: int
    max_chunks: int
    batch: int

    @classmethod
    def of(cls, config: GatewayConfig) -> "IngestionLimits":
        return cls(
            max_attempts=config.vector_store_ingestion_max_attempts,
            lease=timedelta(seconds=config.vector_store_ingestion_lease_sec),
            max_file_bytes=config.vector_store_ingestion_max_file_bytes,
            max_chunks=config.vector_store_ingestion_max_chunks_per_file,
            batch=config.vector_store_ingestion_embedding_batch,
        )


@dataclass(frozen=True)
class _Claim:
    job_id: uuid.UUID
    attempt: int
    store_id: str
    file_id: str
    api_key_id: str | None
    checkpoint: dict[str, Any] | None


@dataclass
class _Target:
    """What one job writes to, read once at its start."""

    workspace_id: uuid.UUID
    database: ResolvedDatabase
    collection: str
    collection_created: bool
    model: str
    dimension: int | None
    index_version: int
    attributes: dict[str, Any]
    max_tokens: int
    overlap_tokens: int
    written: list[str] = field(default_factory=list)


class _Lost(Exception):
    """This worker's claim no longer holds the job: it was claimed again, or deleted with its file or store."""


def _now() -> datetime:
    return datetime.now(UTC)


def _backoff(attempt: int) -> timedelta:
    wait: timedelta = _FIRST_BACKOFF * 4 ** max(attempt - 1, 0)
    return min(wait, _MAX_BACKOFF)


def _chunk_sizes(strategy: dict[str, Any] | None) -> tuple[int, int]:
    static = (strategy or {}).get("static") or {}
    return (
        int(static.get("max_chunk_size_tokens", DEFAULT_MAX_CHUNK_SIZE_TOKENS)),
        int(static.get("chunk_overlap_tokens", DEFAULT_CHUNK_OVERLAP_TOKENS)),
    )


def _storable_attributes(attributes: dict[str, Any] | None) -> dict[str, Any]:
    """A file's attributes as chunk metadata: keys any-vector can store and ingestion does not reserve."""
    return {
        key: value
        for key, value in (attributes or {}).items()
        if key not in _RESERVED_KEYS and _METADATA_KEY.fullmatch(key) and isinstance(value, str | int | float | bool)
    }


def _extraction_refusal(detail: str) -> IngestionRefusedError:
    if detail.startswith("unsupported format"):
        return IngestionRefusedError("unsupported_file", "This file's format is not supported.")
    if detail == "no extractable text":
        return IngestionRefusedError("unsupported_file", "No text could be extracted from this file.")
    if "limit" in detail:
        return IngestionRefusedError("invalid_file", "The file expands past the size text can be extracted from.")
    return IngestionRefusedError("invalid_file", "The file could not be read.")


class VectorStoreIngestion:
    """Claims ingestion jobs and runs them, one per call to :meth:`run_once`.

    Built with a source of Units of Work, the Files domain's reads, the embedder,
    the opener that reaches a tenant's database, the deployment's config and a
    name for this worker, which a claimed row records.
    """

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
    ) -> None:
        self._units = units
        self._files = files
        self._embedder = embedder
        self._databases = databases
        self._config = config
        self._limits = IngestionLimits.of(config)
        self._worker = worker
        self._clock = clock

    @staticmethod
    def chunk_id(store_id: str, file_id: str, index_version: int, ordinal: int) -> str:
        """The id a chunk is written under: the same for the same chunk of the same file in the same index, always."""
        return str(uuid.uuid5(_CHUNK_NAMESPACE, f"{store_id}/{file_id}/{index_version}/{ordinal}"))

    @staticmethod
    async def run_workers(
        build: Callable[[], "VectorStoreIngestion"], *, concurrency: int, poll_interval: float
    ) -> None:
        """Run ``concurrency`` loops that each claim and ingest one file at a time, until shutdown.

        A loop that finds nothing waits ``poll_interval``; one that finished a job looks again at once. Each
        waits once before its first look, so the app it serves has finished starting.
        """

        async def loop() -> None:
            ingestion = build()
            await asyncio.sleep(poll_interval)
            while True:
                try:
                    ran = await ingestion.run_once()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # An escaping error would end this loop, and nothing restarts it.
                    logger.warning("Vector store ingestion failed; retrying in %ss", poll_interval, exc_info=True)
                    ran = False
                if not ran:
                    await asyncio.sleep(poll_interval)

        await asyncio.gather(*(loop() for _ in range(concurrency)))

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator[VectorStoreRepositories]:
        """One transaction, committed when the block ends."""
        async with self._units() as uow, uow:
            yield VectorStoreRepositories.on(uow)

    async def run_once(self) -> bool:
        """Claim one job and run it to an end: completed, failed, queued for a retry, or dropped. False when idle."""
        now = self._clock()
        async with self._tx() as repos:
            job = await repos.jobs.claim_next(
                worker=self._worker, now=now, lease_expired_before=now - self._limits.lease
            )
            if job is None:
                return False
            assert job.file_id is not None  # an ingest_file job always names its file
            claim = _Claim(job.id, job.attempts, job.vector_store_id, job.file_id, job.api_key_id, job.checkpoint)
        logger.info(
            "Ingesting file %s into vector store %s (job %s, attempt %d)",
            claim.file_id,
            claim.store_id,
            claim.job_id,
            claim.attempt,
        )
        await self._run(claim)
        return True

    async def _run(self, claim: _Claim) -> None:
        lost = asyncio.Event()
        beat = asyncio.create_task(self._heartbeat(claim, lost))
        target: _Target | None = None
        try:
            if claim.attempt > self._limits.max_attempts:
                # Taken over after a worker died on its last attempt.
                await self._fail(claim, None, "server_error", "Ingestion did not finish after several attempts.")
                return
            target = await self._target(claim)
            if target is None:
                return
            await self._ingest(claim, target, lost)
        except _Lost:
            await self._on_lost(claim, target)
        except IngestionRefusedError as exc:
            await self._fail(claim, target, exc.code, exc.message)
        except IngestionRetryableError as exc:
            await self._retry_or_fail(claim, target, exc.message)
        except asyncio.CancelledError:
            # Shutdown: the job stays claimed and another worker takes it over once the lease expires.
            raise
        except Exception:
            logger.exception("Ingestion of file %s in vector store %s failed", claim.file_id, claim.store_id)
            await self._retry_or_fail(claim, target, "The file could not be ingested.")
        finally:
            beat.cancel()
            with suppress(asyncio.CancelledError):
                await beat

    async def _heartbeat(self, claim: _Claim, lost: asyncio.Event) -> None:
        interval = self._limits.lease.total_seconds() / 3
        while True:
            await asyncio.sleep(interval)
            try:
                async with self._tx() as repos:
                    alive = await repos.jobs.heartbeat(claim.job_id, claim.attempt, self._clock())
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning("Could not report on ingestion job %s", claim.job_id, exc_info=True)
                continue
            if not alive:
                lost.set()
                return

    # The job's steps.

    async def _target(self, claim: _Claim) -> _Target | None:
        """Read the store, the file and the database the job writes to. None when there is nothing to do."""
        async with self._tx() as repos:
            job = await repos.jobs.held(claim.job_id, claim.attempt)
            store = await repos.stores.by_id(claim.store_id)
            row = await repos.files.in_store(claim.store_id, claim.file_id)
            if job is None or store is None or row is None:
                raise _Lost
            if row.status != VectorStoreFileStatus.IN_PROGRESS:
                # Cancelled, or finished by an earlier claim: nothing to ingest.
                await repos.jobs.change(job, {"status": VectorStoreJobStatus.CANCELLED, "updated_at": self._clock()})
                return None
            try:
                if store.connection_id is None:
                    database = operator_database(self._config)
                else:
                    connection = await repos.connections.in_workspace(store.connection_id, store.workspace_id)
                    if connection is None:
                        raise NoVectorDatabaseError
                    database = tenant_database(connection, use_recorded_capabilities=True)
            except (NoVectorDatabaseError, VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError):
                raise IngestionRefusedError(
                    "server_error", "The store's vector database is not configured or its key cannot be read."
                ) from None
            max_tokens, overlap_tokens = _chunk_sizes(row.chunking_strategy)
            return _Target(
                workspace_id=store.workspace_id,
                database=database,
                collection=store.collection_name,
                collection_created=store.collection_created,
                model=store.embedding_model,
                dimension=store.embedding_dimension,
                index_version=store.index_version,
                attributes=_storable_attributes(row.attributes),
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )

    async def _ingest(self, claim: _Claim, target: _Target, lost: asyncio.Event) -> None:
        user_id = await self._embedder.billed_user(claim.api_key_id, target.workspace_id)
        assert claim.api_key_id is not None  # billed_user refuses a job with no key
        filename, data, mime_type = await self._read(claim.file_id, FileScope(user_id, target.workspace_id))
        extracted = await extract_text_from_file(data, mime_type, filename)
        del data
        if not extracted.ok:
            raise _extraction_refusal(extracted.detail)
        limit = self._limits.max_chunks
        chunks = await asyncio.to_thread(
            lambda: list(
                islice(
                    chunk_text(extracted.text, max_tokens=target.max_tokens, overlap_tokens=target.overlap_tokens),
                    limit + 1,
                )
            )
        )
        if not chunks:
            raise IngestionRefusedError("unsupported_file", "No text could be extracted from this file.")
        if len(chunks) > limit:
            raise IngestionRefusedError(
                "invalid_file", f"The file makes more than {limit} chunks, the most this deployment ingests per file."
            )

        start = 0
        checkpoint = claim.checkpoint or {}
        if checkpoint.get("index_version") == target.index_version:
            start = int(checkpoint.get("next_ordinal", 0))
        for offset in range(start, len(chunks), self._limits.batch):
            if lost.is_set():
                raise _Lost
            batch = chunks[offset : offset + self._limits.batch]
            vectors = await self._embedder.embed(claim.api_key_id, target.model, [chunk.text for chunk in batch])
            if len(vectors) != len(batch):
                raise IngestionRetryableError("The embedding model answered with the wrong number of vectors.")
            await self._ensure_collection(claim, target, len(vectors[0]))
            await self._write(claim, target, batch, vectors, filename)
        await self._complete(claim, target, chunks)

    async def _read(self, file_id: str, scope: FileScope) -> tuple[str | None, bytes, str]:
        async with self._files() as files:
            if files is None:
                raise IngestionRetryableError("File storage is not available.")
            try:
                record = await files.stored_file(file_id, scope)
            except FileNotServedError:
                raise IngestionRefusedError("invalid_file", "The file is no longer available.") from None
            if record.bytes > self._limits.max_file_bytes:
                raise IngestionRefusedError(
                    "invalid_file",
                    f"The file is larger than {self._limits.max_file_bytes} bytes, the most this deployment ingests.",
                )
            staged = await files.staged_upload(file_id, scope)
            if staged is None:
                raise IngestionRefusedError("invalid_file", "The file is no longer available.")
            try:
                data = await files.read_bytes(staged)
            except Exception as exc:
                logger.warning("Could not read file %s for ingestion: %s", file_id, type(exc).__name__)
                raise IngestionRetryableError("The file's bytes could not be read.") from None
        return record.filename, data, record.mime_type

    async def _ensure_collection(self, claim: _Claim, target: _Target, dimension: int) -> None:
        """Check the vectors fit the store, creating its collection from the first ones when it has none.

        Creating a collection is idempotent in any-vector, so two files that both
        find none create the one collection the store's name gives; recording it
        is conditional, so one records it and the other only reads it back.
        """
        if target.dimension is not None and target.dimension != dimension:
            raise IngestionRefusedError(
                "server_error",
                f"The embedding model returned vectors of {dimension} dimensions; the store holds {target.dimension}.",
            )
        if target.collection_created:
            return
        try:
            async with self._databases.open(target.database) as client:
                await client.create_collection(target.collection, dimension=dimension, indexed_keys=[_FILE_ID_KEY])
        except DimensionMismatchError:
            raise IngestionRefusedError(
                "server_error", "The store's collection has another dimension than the embedding model returns."
            ) from None
        except (AnyVectorError, ValueError) as exc:
            raise self._database_failure(exc) from None
        # Before it is recorded, so a store deleted meanwhile has this collection dropped (``_on_lost``).
        target.collection_created = True
        async with self._tx() as repos:
            if await repos.stores.by_id(claim.store_id) is None:
                raise _Lost
            recorded = await repos.stores.record_collection(claim.store_id, dimension)
            store = await repos.stores.by_id(claim.store_id)
        if store is None:
            raise _Lost
        if store.embedding_dimension != dimension:
            raise IngestionRefusedError(
                "server_error", "The store's collection has another dimension than the embedding model returns."
            )
        if recorded:
            logger.info("Created the collection of vector store %s with dimension %d", claim.store_id, dimension)
        target.dimension = dimension

    async def _write(
        self, claim: _Claim, target: _Target, batch: Sequence[Chunk], vectors: list[list[float]], filename: str | None
    ) -> None:
        ids = [self.chunk_id(claim.store_id, claim.file_id, target.index_version, chunk.ordinal) for chunk in batch]
        points = [
            Point(
                id=point_id,
                vector=vector,
                text=chunk.text,
                metadata={
                    **target.attributes,
                    _FILE_ID_KEY: claim.file_id,
                    "vector_store_id": claim.store_id,
                    "chunk_index": chunk.ordinal,
                    "start_char": chunk.start,
                    "end_char": chunk.end,
                    **({"filename": filename} if filename else {}),
                },
            )
            for point_id, chunk, vector in zip(ids, batch, vectors, strict=True)
        ]
        try:
            async with self._databases.open(target.database) as client:
                await client.upsert(target.collection, points)
        except DimensionMismatchError:
            raise IngestionRefusedError(
                "server_error", "The store's collection has another dimension than the embedding model returns."
            ) from None
        except NotFoundError:
            await self._still_held(claim)
            raise IngestionRefusedError(
                "server_error", "The store's collection is missing from its vector database."
            ) from None
        except (AnyVectorError, ValueError) as exc:
            raise self._database_failure(exc) from None
        target.written.extend(ids)
        async with self._tx() as repos:
            job = await repos.jobs.held(claim.job_id, claim.attempt)
            if job is None:
                raise _Lost
            await repos.chunks.record(
                claim.store_id,
                claim.file_id,
                target.index_version,
                [(point_id, chunk.ordinal) for point_id, chunk in zip(ids, batch, strict=True)],
            )
            await repos.jobs.change(
                job,
                {
                    "checkpoint": {"index_version": target.index_version, "next_ordinal": batch[-1].ordinal + 1},
                    "heartbeat_at": self._clock(),
                },
            )

    async def _complete(self, claim: _Claim, target: _Target, chunks: Sequence[Chunk]) -> None:
        async with self._tx() as repos:
            job = await repos.jobs.held(claim.job_id, claim.attempt)
            row = await repos.files.in_store(claim.store_id, claim.file_id)
            if job is None or row is None:
                raise _Lost
            await repos.files.change(
                row,
                {
                    "status": VectorStoreFileStatus.COMPLETED,
                    "last_error_code": None,
                    "last_error_message": None,
                    "chunk_count": len(chunks),
                    "usage_bytes": sum(len(chunk.text.encode()) for chunk in chunks),
                    "index_version": target.index_version,
                },
            )
            await repos.jobs.change(
                job, {"status": VectorStoreJobStatus.SUCCEEDED, "last_error": None, "updated_at": self._clock()}
            )
        INGESTED_FILES.labels(outcome="completed").inc()
        logger.info("Ingested file %s into vector store %s: %d chunks", claim.file_id, claim.store_id, len(chunks))

    # Endings other than success.

    async def _still_held(self, claim: _Claim) -> None:
        async with self._tx() as repos:
            if await repos.jobs.held(claim.job_id, claim.attempt) is None:
                raise _Lost

    def _database_failure(self, exc: AnyVectorError | ValueError) -> Exception:
        if isinstance(exc, CapabilityNotSupportedError | ValueError):
            return IngestionRefusedError("server_error", "The vector database refused the chunks.")
        logger.warning("Vector database call failed during ingestion: %s", failure_tag(exc))
        return IngestionRetryableError(f"The vector database could not be written to ({failure_reason(exc)}).")

    async def _retry_or_fail(self, claim: _Claim, target: _Target | None, message: str) -> None:
        if claim.attempt >= self._limits.max_attempts:
            await self._fail(claim, target, "server_error", message)
            return
        try:
            async with self._tx() as repos:
                job = await repos.jobs.held(claim.job_id, claim.attempt)
                if job is None:
                    raise _Lost
                await repos.jobs.change(
                    job,
                    {
                        "status": VectorStoreJobStatus.QUEUED,
                        "run_after": self._clock() + _backoff(claim.attempt),
                        "claimed_by": None,
                        "heartbeat_at": None,
                        "last_error": message[:1024],
                        "updated_at": self._clock(),
                    },
                )
        except _Lost:
            await self._on_lost(claim, target)
            return
        INGESTED_FILES.labels(outcome="retried").inc()
        logger.info("Ingestion of file %s will be retried (attempt %d failed)", claim.file_id, claim.attempt)

    async def _fail(self, claim: _Claim, target: _Target | None, code: str, message: str) -> None:
        """Fail the file with OpenAI's error code, deleting whatever chunks of it were written."""
        removed = target is not None and await self._delete_file_chunks(claim, target)
        async with self._tx() as repos:
            job = await repos.jobs.held(claim.job_id, claim.attempt)
            row = await repos.files.in_store(claim.store_id, claim.file_id)
            if job is None or row is None:
                lost = True
            else:
                lost = False
                if removed:
                    await repos.chunks.forget_file(claim.store_id, claim.file_id)
                await repos.files.change(
                    row,
                    {
                        "status": VectorStoreFileStatus.FAILED,
                        "last_error_code": code,
                        "last_error_message": message[:1024],
                        "chunk_count": 0,
                        "usage_bytes": 0,
                    },
                )
                await repos.jobs.change(
                    job,
                    {"status": VectorStoreJobStatus.FAILED, "last_error": message[:1024], "updated_at": self._clock()},
                )
        if lost:
            await self._on_lost(claim, target)
            return
        INGESTED_FILES.labels(outcome="failed").inc()
        logger.info("Ingestion of file %s in vector store %s failed: %s", claim.file_id, claim.store_id, code)

    async def _on_lost(self, claim: _Claim, target: _Target | None) -> None:
        """Stop, and remove what this job may have written after a delete cleaned up behind it.

        A job claimed again by another worker is that worker's to finish. A job
        that is gone went with its file or its store: the file's chunks are
        deleted, or the store's whole collection is dropped.
        """
        async with self._tx() as repos:
            if await repos.jobs.get(claim.job_id) is not None:
                logger.info("Ingestion job %s was taken over by another worker", claim.job_id)
                return
            store_gone = await repos.stores.by_id(claim.store_id) is None
        INGESTED_FILES.labels(outcome="cancelled").inc()
        if target is None or not target.collection_created:
            return
        if store_gone:
            try:
                async with self._databases.open(target.database) as client:
                    await client.drop_collection(target.collection)
            except (AnyVectorError, ValueError) as exc:
                logger.warning(
                    "Could not drop the collection of deleted vector store %s: %s", claim.store_id, failure_tag(exc)
                )
            return
        await self._delete_file_chunks(claim, target)
        logger.info("Ingestion of file %s stopped: it was removed from vector store %s", claim.file_id, claim.store_id)

    async def _delete_file_chunks(self, claim: _Claim, target: _Target) -> bool:
        """Delete the file's chunks from the collection. True when none can be left there."""
        if not target.collection_created:
            return True
        async with self._tx() as repos:
            recorded = list(await repos.chunks.ids_for_file(claim.store_id, claim.file_id))
        ids = list(dict.fromkeys([*recorded, *target.written]))
        try:
            async with self._databases.open(target.database) as client:
                if Capability.DELETE_BY_FILTER in await client.capabilities():
                    await client.delete_where(target.collection, eq(_FILE_ID_KEY, claim.file_id))
                elif ids:
                    await client.delete(target.collection, ids)
        except NotFoundError:
            return True
        except (AnyVectorError, ValueError) as exc:
            logger.warning(
                "Could not delete the chunks of file %s from vector store %s: %s",
                claim.file_id,
                claim.store_id,
                failure_tag(exc),
            )
            return False
        return True
