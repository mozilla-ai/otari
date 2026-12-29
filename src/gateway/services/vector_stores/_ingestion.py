"""Attempts at a file share a generation while they cut and embed it alike, so a write that lands
late puts the same chunk under the same id. An attempt that cuts it otherwise takes a new
generation, and nothing deletes by id inside a generation still being written.
"""

import asyncio
import concurrent.futures
import contextvars
import hashlib
import json
import math
import re
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from itertools import islice
from typing import Any, Protocol

from any_vector import (
    AnyVector,
    AnyVectorError,
    AuthenticationError,
    Capability,
    CapabilityNotSupportedError,
    DimensionMismatchError,
    DistanceMismatchError,
    MissingSettingError,
    NotFoundError,
    Point,
    ProviderError,
    ProviderMetadata,
    UnsupportedProviderError,
    and_,
    eq,
    in_,
)
from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import FileNotServedError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import (
    NoVectorDatabaseError,
    VectorDatabaseUnavailableError,
    WorkspacePostgresDisabledError,
)
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.vector_stores import (
    VectorStore,
    VectorStoreFile,
    VectorStoreFileStatus,
    VectorStoreJob,
    VectorStoreJobKind,
    VectorStoreJobStatus,
    VectorStoreReindexReason,
)
from gateway.repositories.tenancy import WorkspaceRepository
from gateway.repositories.vector_stores import VectorStoreRepositories, WrittenChunks
from gateway.schemas.vector_stores import DEFAULT_CHUNK_OVERLAP_TOKENS, DEFAULT_MAX_CHUNK_SIZE_TOKENS
from gateway.services import file_extractors
from gateway.services.files import FileScope, StagedFile
from gateway.services.vector_stores._chunking import CHUNKER_VERSION, Chunk, chunk_text, count_tokens
from gateway.services.vector_stores._database import (
    ACCOUNT_FAILURES,
    CLEANUP_SECONDS,
    FILE_ID_KEY,
    GENERATION_KEY,
    OPERATION_SECONDS,
    ResolvedDatabase,
    VectorDatabaseOpener,
    failure_reason,
    failure_tag,
    fixed_address,
    kept_values,
    opened,
    operator_database,
    region_of,
    same_database,
    tenant_database,
)
from gateway.services.vector_stores._idle import IdlePoll, work_queued
from gateway.services.vector_stores._removals import (
    DATABASE_WIDE,
    VectorStoreRemovals,
    collections_by_version,
    late_writes_window,
    stage_abandoned_collection,
)

_RESERVED_KEYS = frozenset(
    {FILE_ID_KEY, GENERATION_KEY, "vector_store_id", "chunk_index", "chunk_part", "start_char", "end_char", "filename"}
)
_METADATA_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Fixed: changing the namespace would orphan every chunk already written.
_CHUNK_NAMESPACE = uuid.UUID("6f1d2f0e-7a3b-4c51-9a55-3b8f0c2d9e41")
_FIRST_BACKOFF = timedelta(seconds=15)
_MAX_BACKOFF = timedelta(minutes=15)
_WRITE_RETRY_WAITS: tuple[float, ...] = (1.0, 4.0)
_READ_SECONDS = 300.0
# The longest a file waits, once written, for searches to find it before it is completed anyway.
_SEARCHABLE_SECONDS = 120.0
_FIRST_SEARCHABLE_WAIT = 0.25
_PASSING_FAILURES = frozenset({"timeout", "network", "rate_limited", "server_error"})
_LONGEST_SEARCHABLE_WAIT = 5.0
# Encoding this many vector values holds the event loop for about 30 ms.
_WRITE_VALUES = 100_000
_MIN_SPLIT_CHARS = 32
_MAX_SPLIT_DEPTH = 4
_PERMANENT_DATABASE_ERRORS: tuple[type[AnyVectorError], ...] = (
    DimensionMismatchError,
    DistanceMismatchError,
    CapabilityNotSupportedError,
)
_CONNECTION_ERRORS: tuple[type[AnyVectorError], ...] = (
    AuthenticationError,
    MissingSettingError,
    UnsupportedProviderError,
)
# any-vector raises ValueError only before it sends, so it leaves nothing in flight; an unreadable
# answer is an AnyVectorError.
_NOTHING_IN_FLIGHT: tuple[type[AnyVectorError] | type[ValueError], ...] = (
    ValueError,
    *_PERMANENT_DATABASE_ERRORS,
    *_CONNECTION_ERRORS,
)
# Together with the pool's drain wait this stays under the app's five second shutdown bound per
# worker, so the hand-back is not cut off.
_SETTLE_SECONDS = 2.0
_RELEASE_SECONDS = 2.0
_UNWIND_SECONDS = 0.2
_DRAIN_SECONDS = 0.25
# A time limit cannot stop a thread, so a running extraction holds a pool slot instead of leaving a
# new thread per retry.
_EXTRACTION_POOLS: dict[int, concurrent.futures.ThreadPoolExecutor] = {}
# A retry waits for the extraction still running for a store's file rather than starting a second.
_EXTRACTING: dict[tuple[str, str], concurrent.futures.Future[Any]] = {}
# Held to change ``_EXTRACTING``: an extraction ends on its pool thread while the event loop
# registers another.
_EXTRACTING_LOCK = threading.Lock()


def _extraction_pool(size: int) -> concurrent.futures.ThreadPoolExecutor:
    pool = _EXTRACTION_POOLS.get(size)
    if pool is None:
        pool = _EXTRACTION_POOLS.setdefault(
            size, concurrent.futures.ThreadPoolExecutor(max_workers=size, thread_name_prefix="vector-store-extract")
        )
    return pool


def _start_extraction(
    size: int, key: tuple[str, str], data: bytes, mime_type: str, filename: str | None
) -> concurrent.futures.Future[file_extractors.ExtractionResult]:
    """The bytes sit in a box emptied once extraction starts or is given up, since a cancelled
    queued task stays in the executor's queue.
    """
    box = [data]

    def extract() -> file_extractors.ExtractionResult:
        return file_extractors.extract_text_sync(box.pop(), mime_type, filename)

    with _EXTRACTING_LOCK:
        future = _extraction_pool(size).submit(extract)
        _EXTRACTING[key] = future

    def ended(done: concurrent.futures.Future[file_extractors.ExtractionResult]) -> None:
        box.clear()
        with _EXTRACTING_LOCK:
            if _EXTRACTING.get(key) is done:
                del _EXTRACTING[key]

    future.add_done_callback(ended)
    return future


_KEPT_SWEEP_WAIT = 60.0
# How long the sweep leaves a database alone after a failure of the database as a whole, so its other files do not each
# wait out the same timeout before another database's.
_KEPT_SKIP = timedelta(minutes=10)
# Two, so one database that never answers leaves a loop for the others' removals.
_REMOVAL_LOOPS = 2

INGESTED_FILES = Counter(
    "gateway_vector_store_ingestions",
    "Vector store ingestion jobs a worker finished, by outcome: completed, failed, retried, or cancelled",
    ["outcome"],
    registry=REGISTRY,
)


class IngestionRefusedError(Exception):
    """``code`` is OpenAI's ``last_error.code``; ``resumable`` keeps embedded chunks so attaching
    the file again carries on after them.
    """

    def __init__(
        self,
        code: str,
        message: str,
        *,
        resumable: bool = False,
        reason: VectorStoreReindexReason | None = None,
        for_the_run: str | None = None,
    ) -> None:
        """``reason`` names what is wrong when it is not the file: it would refuse every other file too.
        ``for_the_run`` is what a re-index paused by it says, where that is more than the reason's own text.
        """
        super().__init__(message)
        self.code = code
        self.message = message
        self.resumable = resumable
        self.reason = reason
        self.for_the_run = for_the_run


class FilesNotHandedBackError(Exception):
    """A stop left a file claimed: it waits for its lease to run out, and the try counts."""


class TextRefusedError(IngestionRefusedError):
    """The provider refused the call for what was in it, which can be the text or how the model is set up."""


class IngestionRetryableError(Exception):
    def __init__(self, message: str, *, reason: VectorStoreReindexReason | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.reason = reason


class IngestionRateLimitedError(IngestionRetryableError):
    def __init__(self) -> None:
        super().__init__("The embedding calls were rate limited.", reason=VectorStoreReindexReason.EMBEDDING_MODEL)


class DatabaseBusyError(IngestionRetryableError):
    """This process reads too much from vector databases at once, which says nothing of the file or its database."""


class EmbeddingInputTooLongError(Exception): ...


class EmbeddingTargetMovedError(Exception): ...


@dataclass(frozen=True)
class ActingKey:
    api_key_id: str
    user_id: str
    workspace_id: uuid.UUID


class Embedder(Protocol):
    """Every call given an ``ActingKey`` refuses once the key can no longer act or belongs to
    another user or workspace.
    """

    async def resolve(self, acting: ActingKey, model: str) -> str | None: ...

    def text_limit(self, target: str) -> int | None:
        """The most tokens a resolved model takes in one text, None where Otari does not know it."""
        ...

    async def identify(self, api_key_id: str | None, workspace_id: uuid.UUID, user_id: str | None) -> ActingKey: ...

    async def confirm(self, acting: ActingKey) -> None: ...

    async def embed(
        self,
        acting: ActingKey,
        model: str,
        inputs: list[str],
        country: str | None,
        dimensions: int | None = None,
        *,
        before_sending: Callable[[], Awaitable[None]],
        billed: Callable[[Decimal | None], Awaitable[None]],
    ) -> list[list[float]]:
        """``before_sending`` runs once the call is admitted and its cost reserved; what it raises
        propagates with nothing sent, billed or recorded. ``billed`` gets what an answered call cost, None where it
        had no price, whether or not its vectors are any use.
        """
        ...


class IngestedFiles(Protocol):
    async def stored_file(self, file_id: str, scope: FileScope) -> Any: ...

    async def staged_upload(self, file_id: str, scope: FileScope) -> StagedFile | None: ...

    async def read_bytes(self, staged: StagedFile) -> bytes: ...


class Steering(Protocol):
    async def steer_once(self) -> bool: ...

    async def any_moving(self) -> bool: ...


UnitsOfWork = Callable[[], AbstractAsyncContextManager[UnitOfWork]]
FilesOpener = Callable[[], AbstractAsyncContextManager[IngestedFiles | None]]


@dataclass(frozen=True)
class IngestionLimits:
    max_attempts: int
    lease: timedelta
    job_timeout: float
    kept_for: timedelta
    max_file_bytes: int
    max_chunks: int
    batch: int
    concurrency: int = 1
    workspace_cap: int = 0

    @classmethod
    def of(cls, config: GatewayConfig) -> "IngestionLimits":
        return cls(
            max_attempts=config.vector_store_ingestion_max_attempts,
            lease=timedelta(seconds=config.vector_store_ingestion_lease_sec),
            job_timeout=float(config.vector_store_ingestion_job_timeout_sec),
            kept_for=timedelta(days=config.vector_store_ingestion_kept_chunks_days),
            max_file_bytes=config.vector_store_ingestion_max_file_bytes,
            max_chunks=config.vector_store_ingestion_max_chunks_per_file,
            batch=config.vector_store_ingestion_embedding_batch,
            concurrency=config.vector_store_ingestion_concurrency,
            workspace_cap=config.vector_store_ingestion_max_running_per_workspace,
        )


@dataclass(frozen=True)
class _Claim:
    job_id: uuid.UUID
    attempt: int
    uncounted: int
    store_id: str
    file_id: str
    reindex_id: str | None
    api_key_id: str | None
    user_id: str | None
    client_country: str | None
    checkpoint: dict[str, Any] | None
    generation: uuid.UUID

    @property
    def next_ordinal(self) -> int:
        return int((self.checkpoint or {}).get("next_ordinal", 0))

    @property
    def spent(self) -> int:
        return self.attempt - self.uncounted


class _Fence(Protocol):
    @property
    def job_id(self) -> uuid.UUID: ...

    @property
    def attempt(self) -> int: ...


@dataclass
class _Target:
    workspace_id: uuid.UUID
    database: ResolvedDatabase
    collection: str
    collection_created: bool
    model: str
    model_name: str
    dimension: int | None
    index_version: int
    attributes: dict[str, Any]
    max_tokens: int
    overlap_tokens: int
    generation: uuid.UUID
    country: str | None = None
    # The most tokens sent in one text, None for no known limit.
    text_limit: int | None = None
    acting: ActingKey | None = None
    requested_dimension: int | None = None
    pinned: bool = False
    written: list[str] = field(default_factory=list)
    created_here: bool = False
    # ``unsure`` is never cleared: a write that may still land keeps its ids on record, whatever a
    # later try answered.
    sending: bool = False
    unsure: bool = False
    fingerprint: str = ""
    usage_bytes: int = 0
    # Whether this attempt moved the checkpoint on.
    advanced: bool = False
    # The last write of this attempt that searches may not see yet.
    marker: str | None = None

    @property
    def in_flight(self) -> bool:
        return self.sending or self.unsure


@dataclass(frozen=True)
class _Piece:
    """``part`` is empty for a whole chunk, else the path of halvings that made it (``0``, ``01``,
    ...).
    """

    chunk: Chunk
    part: str
    text: str
    start: int
    end: int
    # How many of the halvings were for the database's sake, which the model's own limit on them does not count.
    fitted: int = 0

    @classmethod
    def whole(cls, chunk: Chunk) -> "_Piece":
        return cls(chunk, "", chunk.text, chunk.start, chunk.end)

    def within(self, limit: int) -> "list[_Piece]":
        """The piece cut until each part is within ``limit`` tokens. A provider may ignore the end of a longer text
        without a word.
        """
        if (self.chunk.tokens if not self.part else count_tokens(self.text)) <= limit:
            return [self]
        halves = self.halves()
        if halves is None:
            raise IngestionRefusedError("invalid_file", _TOO_LONG)
        return [part for half in halves for part in half.within(limit)]

    def fitting(self, most_bytes: int) -> "list[_Piece]":
        """The piece in parts of at most ``most_bytes``, which a chunk of few tokens can pass on padding alone."""
        if len(self.text.encode()) <= most_bytes:
            return [self]
        halves = self._cut() if len(self.text) >= _MIN_SPLIT_CHARS else None
        if halves is None:
            raise IngestionRefusedError(
                "invalid_file", "Part of the file is longer than the vector database takes, even cut small."
            )
        return [
            part for half in halves if half.text for part in replace(half, fitted=len(half.part)).fitting(most_bytes)
        ]

    def halves(self) -> "tuple[_Piece, _Piece] | None":
        if len(self.text) < _MIN_SPLIT_CHARS or len(self.part) - self.fitted >= _MAX_SPLIT_DEPTH:
            return None
        return self._cut()

    def _cut(self) -> "tuple[_Piece, _Piece]":
        text = self.text
        middle = len(text) // 2
        cut = middle
        for distance in range(middle // 2):
            if text[middle - distance].isspace():
                cut = middle - distance
                break
            if text[middle + distance].isspace():
                cut = middle + distance
                break
        left = text[:cut].rstrip()
        right_raw = text[cut:]
        right = right_raw.lstrip()
        right_start = self.start + cut + (len(right_raw) - len(right))
        return (
            _Piece(self.chunk, self.part + "0", left, self.start, self.start + len(left), self.fitted),
            _Piece(self.chunk, self.part + "1", right, right_start, right_start + len(right), self.fitted),
        )


_TOO_LONG = "Part of the file is longer than the embedding model takes, even cut small."


def _fitting(target: "_Target", pieces: Sequence[_Piece]) -> list[_Piece]:
    if target.text_limit is None:
        return list(pieces)
    return [part for piece in pieces for part in piece.within(target.text_limit)]


def _whole_passages(pieces: list[_Piece], most: int) -> list[_Piece]:
    """The first passages whose parts come to at most ``most``, and always one."""
    if len(pieces) <= most:
        return pieces
    end = pieces[most].chunk.ordinal
    return [piece for piece in pieces if piece.chunk.ordinal < max(end, pieces[0].chunk.ordinal + 1)]


class _Source(Protocol):
    """A file's passages, by ordinal."""

    @property
    def count(self) -> int: ...

    @property
    def fingerprint(self) -> str: ...

    @property
    def filename(self) -> str | None: ...

    @property
    def usage_bytes(self) -> int: ...

    async def pieces(self, start: int, end: int) -> list[_Piece]: ...


@dataclass(frozen=True)
class _CutFile:
    chunks: Sequence[Chunk]
    fingerprint: str
    filename: str | None

    @property
    def count(self) -> int:
        return len(self.chunks)

    @property
    def usage_bytes(self) -> int:
        return sum(len(chunk.text.encode()) for chunk in self.chunks)

    async def pieces(self, start: int, end: int) -> list[_Piece]:
        return [_Piece.whole(chunk) for chunk in self.chunks[start:end]]


class _Lost(Exception): ...


class _IndexMoved(Exception):
    """This attempt is over before the file is: its store left the index it writes to, or its re-index stopped."""


def _now() -> datetime:
    return datetime.now(UTC)


def _backoff(attempt: int) -> timedelta:
    # The exponent is capped before it multiplies: 15 s times 4 to the 22nd is past what a timedelta holds.
    steps = min(max(attempt - 1, 0), math.ceil(math.log(_MAX_BACKOFF / _FIRST_BACKOFF, 4)))
    wait: timedelta = _FIRST_BACKOFF * 4**steps
    return min(wait, _MAX_BACKOFF)


def _chunk_sizes(strategy: dict[str, Any] | None) -> tuple[int, int]:
    static = (strategy or {}).get("static") or {}
    return (
        int(static.get("max_chunk_size_tokens", DEFAULT_MAX_CHUNK_SIZE_TOKENS)),
        int(static.get("chunk_overlap_tokens", DEFAULT_CHUNK_OVERLAP_TOKENS)),
    )


def _storable_attributes(attributes: dict[str, Any] | None) -> dict[str, Any]:
    """A float that is not finite is dropped: no database stores NaN or infinity as a filterable
    value.
    """
    return {
        key: value
        for key, value in (attributes or {}).items()
        if key not in _RESERVED_KEYS
        and _METADATA_KEY.fullmatch(key)
        and isinstance(value, str | int | float | bool)
        and not (isinstance(value, float) and not math.isfinite(value))
    }


def _unconfigured() -> IngestionRefusedError:
    """Kept chunks stay, as for a connection that refuses Otari: fixing the configuration makes
    resuming useful.
    """
    return IngestionRefusedError(
        "server_error",
        "The store's vector database is not configured, has changed since the store was created, or its key cannot "
        "be read, which an operator needs to fix.",
        resumable=True,
        reason=VectorStoreReindexReason.VECTOR_DATABASE,
    )


_CONFIGURATION_ERRORS = (NoVectorDatabaseError, VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError)


_TRUNCATED = {
    "text": "The file holds more than 16 MiB of text, the most extracted from one file. Split it and attach the parts.",
    "pages": "The PDF has more than 1,000 pages, the most read from one file. Split it and attach the parts.",
    "workbook": (
        "The spreadsheet holds more cells than can be read from one file. Split it into smaller workbooks and attach "
        "them."
    ),
}


def _extraction_refusal(detail: str) -> IngestionRefusedError:
    if detail.startswith("unsupported format"):
        return IngestionRefusedError("unsupported_file", "This file's format is not supported.")
    if detail == "no extractable text":
        return IngestionRefusedError("unsupported_file", "No text could be extracted from this file.")
    if "limit" in detail:
        return IngestionRefusedError("invalid_file", "The file expands past the size text can be extracted from.")
    return IngestionRefusedError("invalid_file", "The file could not be read.")


def _fingerprint(text_hash: str, target: "_Target") -> str:
    facts = [
        CHUNKER_VERSION,
        text_hash,
        target.max_tokens,
        target.overlap_tokens,
        target.model,
        target.index_version,
        sorted(target.attributes.items()),
    ]
    if target.text_limit is not None and target.text_limit < target.max_tokens:
        facts.append(target.text_limit)
    return hashlib.sha256(json.dumps(facts, default=str).encode()).hexdigest()


def _connection_changed() -> IngestionRetryableError:
    return IngestionRetryableError("The store's vector database connection changed while the file was ingested.")


def _being_stopped() -> bool:
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


async def _settled[T](step: Awaitable[T]) -> T:
    """For a step whose interruption costs money or leaves the job behind; the stop is passed on
    once it ends or ``_SETTLE_SECONDS`` is up.
    """
    task = asyncio.ensure_future(step)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if not task.done():
            with suppress(Exception, asyncio.CancelledError):
                async with asyncio.timeout(_SETTLE_SECONDS):
                    await asyncio.shield(task)
        await _stopped(task)
        raise


async def _detachable[T](step: Awaitable[T]) -> T:
    """The step gets ``_SETTLE_SECONDS`` to settle as it unwinds, and must use nothing its caller
    closes.
    """
    task = asyncio.ensure_future(step)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await _stopped(task, within=_SETTLE_SECONDS)
        raise


async def _stopped(task: "asyncio.Future[Any]", *, within: float | None = None) -> None:
    """A task that outlasts ``within`` goes to ``_STRAGGLERS``, which shutdown waits for before
    closing the engine and database clients.
    """
    task.cancel()
    if task.done():
        with suppress(Exception, asyncio.CancelledError):
            task.result()
        return
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    stragglers = _STRAGGLERS.get()
    if stragglers is not None:
        stragglers.add(task)
        task.add_done_callback(stragglers.discard)
    await asyncio.wait({task}, timeout=_UNWIND_SECONDS if within is None else within)


_STRAGGLERS: contextvars.ContextVar["set[asyncio.Future[Any]] | None"] = contextvars.ContextVar(
    "vector_store_ingestion_stragglers", default=None
)
_NOT_HANDED_BACK: contextvars.ContextVar["list[uuid.UUID] | None"] = contextvars.ContextVar(
    "vector_store_ingestion_not_handed_back", default=None
)


def _pin_lost(target: "_Target") -> IngestionRefusedError:
    # The file's message names the model as the store does; only the log names the deployment's
    # provider instance.
    logger.warning("The embedding model %s a vector store is pinned to no longer resolves", target.model)
    return IngestionRefusedError(
        "server_error",
        f"The store's embedding model {target.model_name}, which its chunks were embedded with, no longer resolves on "
        "this deployment. Restore its configuration, or create a new store.",
        reason=VectorStoreReindexReason.EMBEDDING_MODEL,
    )


def _is_finite(value: Any) -> bool:
    # A provider can answer null, and any-llm passes it on.
    try:
        return math.isfinite(value)
    except (TypeError, OverflowError):
        return False


def _check_vectors(target: "_Target", pieces: Sequence[tuple["_Piece", list[float]]]) -> None:
    widths = {len(vector) for _piece, vector in pieces}
    if not pieces or 0 in widths:
        raise IngestionRetryableError("The embedding model answered with an empty vector.")
    if len(widths) > 1:
        raise IngestionRetryableError("The embedding model answered with vectors of different widths.")
    if not all(_is_finite(value) for _piece, vector in pieces for value in vector):
        raise IngestionRetryableError("The embedding model answered with a vector that is not finite.")
    _check_dimension(target, widths.pop())


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _limits_of(target: "_Target") -> ProviderMetadata:
    return AnyVector.get_provider_metadata(target.database.provider)


def _check_dimension(target: "_Target", dimension: int) -> None:
    widest = _limits_of(target).max_dimension
    if dimension > widest:
        raise IngestionRefusedError(
            "server_error",
            f"The embedding model returned vectors of {dimension} dimensions; the store's database holds at most "
            f"{widest}.",
            reason=VectorStoreReindexReason.EMBEDDING_DIMENSION,
        )
    if target.dimension is not None and target.dimension != dimension:
        raise IngestionRefusedError(
            "server_error",
            f"The embedding model returned vectors of {dimension} dimensions; the store holds {target.dimension}.",
            reason=VectorStoreReindexReason.EMBEDDING_DIMENSION,
        )


def _unexpected() -> IngestionRetryableError:
    return IngestionRetryableError("The file could not be ingested.")


class CollectionMissingError(IngestionRefusedError): ...


def _collection_missing() -> CollectionMissingError:
    return CollectionMissingError(
        "server_error",
        "The store's collection is missing from its vector database.",
        reason=VectorStoreReindexReason.VECTOR_DATABASE,
    )


def safe_text_limit(limit: int | None) -> int | None:
    """Where to cut for a model that takes ``limit`` tokens: Otari's counts are estimates."""
    return None if limit is None else max(1, limit * 4 // 5)


def _collection_mismatch() -> IngestionRefusedError:
    return IngestionRefusedError(
        "server_error",
        "The store's collection has another shape than the embedding model's vectors.",
        reason=VectorStoreReindexReason.VECTOR_DATABASE,
    )


class VectorStoreIngestion:
    _KIND = VectorStoreJobKind.INGEST_FILE
    _OUTCOMES = INGESTED_FILES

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
        # The deployment's database is under None.
        self._kept_skipped: dict[uuid.UUID | None, datetime] = {}
        self._removals = VectorStoreRemovals(units=units, databases=databases, config=config, clock=clock)

    @staticmethod
    def chunk_id(
        store_id: str, file_id: str, generation: uuid.UUID, index_version: int, ordinal: int, part: str = ""
    ) -> str:
        name = f"{store_id}/{file_id}/{generation}/{index_version}/{ordinal}"
        return str(uuid.uuid5(_CHUNK_NAMESPACE, f"{name}/{part}" if part else name))

    @staticmethod
    async def run_workers(
        build: Callable[[], "VectorStoreIngestion"],
        *,
        concurrency: int,
        poll_interval: float,
        longest_wait: float | None = None,
        steering: Callable[[], Steering] | None = None,
    ) -> None:
        """Each loop waits once before its first look, so the app it serves has finished starting.

        While its queue is empty, a loop's wait doubles from ``poll_interval`` to ``longest_wait``, which is also the
        longest a job queued by another process waits to be found. One queued by this process ends the wait, and one
        still to be retried or taken over keeps it at ``poll_interval``.

        Cleanup and ``steering`` have loops of their own: each waits on tenants' databases, which may never
        answer, and must not hold up a file.

        Stopping it raises ``FilesNotHandedBackError`` when a file could not be put back in the queue.
        """

        async def loop(
            kind: str,
            step: Callable[[], Awaitable[bool]],
            idle: float,
            unfinished: Callable[[], Awaitable[bool]] | None = None,
        ) -> None:
            await asyncio.sleep(poll_interval)
            poll = IdlePoll(idle, idle if unfinished is None or longest_wait is None else longest_wait)
            while True:
                seen = work_queued.raised
                try:
                    ran = await step()
                    if ran or (poll.grows and unfinished is not None and await unfinished()):
                        poll.start_over()
                except asyncio.CancelledError:
                    if _being_stopped():
                        raise
                    # A cancelled step is not this loop's stop: ending here would end the loop
                    # silently, since a task group takes it for a stop.
                    logger.warning("Vector store %s was interrupted; retrying in %ss", kind, idle)
                    poll.start_over()
                    ran = False
                except Exception:
                    # An escaping error would end this loop and nothing restarts it.
                    logger.warning("Vector store %s failed; retrying in %ss", kind, idle, exc_info=True)
                    poll.start_over()
                    ran = False
                if _being_stopped():
                    raise asyncio.CancelledError
                if not ran:
                    await poll.rest(seen)

        # A task group, not gather: gather returns on the first loop to end, leaving another mid-
        # transaction while the app closes its engine.
        stragglers: set[asyncio.Future[Any]] = set()
        token = _STRAGGLERS.set(stragglers)
        not_handed_back: list[uuid.UUID] = []
        jobs_token = _NOT_HANDED_BACK.set(not_handed_back)
        try:
            async with asyncio.TaskGroup() as group:
                for _ in range(concurrency):
                    ingestion = build()
                    group.create_task(loop("ingestion", ingestion.run_once, poll_interval, ingestion.any_unfinished))
                if steering is not None:
                    reindexes = steering()
                    group.create_task(loop("re-index", reindexes.steer_once, poll_interval, reindexes.any_moving))
                cleanup = build()
                for _ in range(_REMOVAL_LOOPS):
                    group.create_task(loop("removal", cleanup.remove_once, poll_interval, cleanup.any_unremoved))
                group.create_task(loop("kept chunk cleanup", cleanup.sweep_kept, _KEPT_SWEEP_WAIT))
        except asyncio.CancelledError:
            if not_handed_back:
                raise FilesNotHandedBackError(f"{len(not_handed_back)} file(s) could not be handed back") from None
            raise
        finally:
            _STRAGGLERS.reset(token)
            _NOT_HANDED_BACK.reset(jobs_token)
            try:
                async with asyncio.timeout(_DRAIN_SECONDS):
                    while stragglers:
                        await asyncio.wait(set(stragglers))
            except TimeoutError:
                logger.warning("Shutdown abandoned %d vector store ingestion step(s) still unwinding", len(stragglers))
            except asyncio.CancelledError:
                logger.warning("Shutdown abandoned %d vector store ingestion step(s) still unwinding", len(stragglers))
                raise

    @asynccontextmanager
    async def _tx(self) -> AsyncIterator[VectorStoreRepositories]:
        async with self._units() as uow, uow:
            yield VectorStoreRepositories.on(uow)

    async def run_once(self) -> bool:
        now = self._clock()
        stale = now - self._limits.lease
        claim: _Claim | None = None
        async with self._tx() as repos:
            # Read in a transaction of its own: a claim takes SQLite's one write lock, which an idle
            # worker must not take at every poll.
            ready = await repos.jobs.any_ready(now=now, lease_expired_before=stale, kind=self._KIND)
        if ready:
            async with self._tx() as repos:
                job = await repos.jobs.claim_next(
                    worker=self._worker,
                    now=now,
                    lease_expired_before=stale,
                    workspace_cap=self._limits.workspace_cap if self._KIND == VectorStoreJobKind.INGEST_FILE else 0,
                    kind=self._KIND,
                )
                claim = None if job is None else self._claim_of(job)
        if claim is None:
            return False
        logger.info(
            "Ingesting file %s into vector store %s (job %s, attempt %d)",
            claim.file_id,
            claim.store_id,
            claim.job_id,
            claim.attempt,
        )
        await self._run(claim)
        return True

    async def any_unfinished(self) -> bool:
        async with self._tx() as repos:
            return await repos.jobs.any_unfinished()

    @staticmethod
    def _claim_of(job: VectorStoreJob) -> _Claim:
        assert job.file_id is not None
        return _Claim(
            job.id,
            job.attempts,
            job.uncounted_attempts,
            job.vector_store_id,
            job.file_id,
            job.reindex_id,
            job.api_key_id,
            job.user_id,
            job.client_country,
            job.checkpoint,
            job.generation,
        )

    async def _run(self, claim: _Claim) -> None:
        beat = asyncio.create_task(self._heartbeat(claim))
        target: _Target | None = None
        try:
            try:
                target = await self._target(claim)
                if target is None:
                    return
                if await self._spent(claim) > self._limits.max_attempts:
                    raise IngestionRetryableError("Ingestion did not finish after several attempts.")
                await self._ingest_in_time(claim, target)
            except _Lost:
                await _settled(self._on_lost(claim, target))
            except _IndexMoved:
                logger.info("File %s of vector store %s goes back in the queue", claim.file_id, claim.store_id)
                await _settled(self._hand_back(claim))
            except IngestionRefusedError as exc:
                await _settled(self._refused(claim, target, exc))
            except IngestionRetryableError as exc:
                await _settled(self._retry_or_fail(claim, target, exc))
            except asyncio.CancelledError:
                if _being_stopped():
                    raise
                # Counted as a try like any failure: handed back as at shutdown, it could come round
                # for ever.
                logger.warning("Ingestion of file %s was interrupted by a cancelled step", claim.file_id)
                await _settled(self._retry_or_fail(claim, target, _unexpected()))
            except Exception:
                logger.exception("Ingestion of file %s in vector store %s failed", claim.file_id, claim.store_id)
                await _settled(self._retry_or_fail(claim, target, _unexpected()))
        except asyncio.CancelledError:
            if not _being_stopped():
                logger.warning(
                    "Ending ingestion job %s was interrupted by a cancelled step; it waits for its lease to run out",
                    claim.job_id,
                )
                return
            # Shutdown hands the job back without spending its attempt, fenced on this claim so an
            # ending that already committed stays.
            beat.cancel()
            await self._release(claim)
            raise
        finally:
            # Bounded: its rollback can wait on a database that stopped answering.
            await _stopped(beat)

    async def _spent(self, claim: _Claim) -> int:
        """The tries used, as they count now: a store that moves gives its uploads theirs back, running ones too."""
        async with self._tx() as repos:
            job = await repos.jobs.get(claim.job_id)
        if job is None or job.attempts != claim.attempt:
            return claim.spent
        return job.attempts - job.uncounted_attempts

    async def _heartbeat(self, claim: _Fence) -> None:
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
                return

    async def _release(self, claim: _Fence) -> None:
        async def release() -> bool:
            async with self._tx() as repos:
                return await repos.jobs.release(claim.job_id, claim.attempt, self._clock())

        task = asyncio.ensure_future(release())
        try:
            async with asyncio.timeout(_RELEASE_SECONDS):
                released = await asyncio.shield(task)
        except (Exception, asyncio.CancelledError):
            await _stopped(task)
            # Cut off during its commit, it may have landed; only one that finished is known to have.
            if not task.done() or task.cancelled() or task.exception() is not None:
                if (not_handed_back := _NOT_HANDED_BACK.get()) is not None:
                    not_handed_back.append(claim.job_id)
                logger.warning("Could not hand back ingestion job %s at shutdown", claim.job_id, exc_info=True)
                return
            released = task.result()
        if released:
            logger.info("Handed back ingestion job %s at shutdown", claim.job_id)

    async def _hand_back(self, claim: _Claim, error: str | None = None) -> None:
        """Queue the file again without counting the try."""
        async with self._tx() as repos:
            await repos.jobs.release(claim.job_id, claim.attempt, self._clock(), error=error)

    @staticmethod
    async def _hold(
        repos: VectorStoreRepositories, claim: _Claim
    ) -> tuple[VectorStore | None, VectorStoreFile | None, VectorStoreJob | None]:
        """Locks in the domain's written order (``_service``) so a worker and a route wait rather
        than deadlock; the job is None unless this claim holds it.
        """
        store = await repos.stores.by_id_held(claim.store_id)
        row = await repos.files.in_store_locked(claim.store_id, claim.file_id)
        job = await repos.jobs.held(claim.job_id, claim.attempt)
        if (store is not None and store.removing_at is not None) or (row is not None and row.removing_at is not None):
            job = None
        return store, row, job

    @staticmethod
    def _uses(store: VectorStore, target: _Target) -> bool:
        return store.index_version == target.index_version

    async def _held(
        self, repos: VectorStoreRepositories, claim: _Claim, target: _Target
    ) -> tuple[VectorStore, VectorStoreFile, VectorStoreJob]:
        """As ``_hold``, for a step that writes: held, the store cannot leave the index before the step commits."""
        store, row, job = await self._hold(repos, claim)
        if store is None or row is None or job is None:
            raise _Lost
        if not self._uses(store, target):
            raise _IndexMoved
        return store, row, job

    async def _target(self, claim: _Claim) -> _Target | None:
        async with self._tx() as repos:
            store, row, job = await self._hold(repos, claim)
            if job is None or store is None or row is None:
                raise _Lost
            if row.status != VectorStoreFileStatus.IN_PROGRESS:
                await self._settle(
                    repos, claim, {"status": VectorStoreJobStatus.CANCELLED, "updated_at": self._clock()}
                )
                return None
            database = await self._database_of(repos, store)
            max_tokens, overlap_tokens = _chunk_sizes(row.chunking_strategy)
            return _Target(
                workspace_id=store.workspace_id,
                database=database,
                collection=store.collection_name,
                collection_created=store.collection_created,
                model=store.embedding_target or store.embedding_model,
                model_name=store.embedding_model,
                dimension=store.embedding_dimension,
                index_version=store.index_version,
                attributes=_storable_attributes(row.attributes),
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                generation=claim.generation,
                country=claim.client_country,
                text_limit=store.embedding_text_limit,
                requested_dimension=store.embedding_dimension if store.embedding_dimension_requested else None,
                pinned=store.embedding_target is not None,
            )

    async def _ingest_in_time(self, claim: _Claim, target: _Target) -> None:
        deadline = asyncio.timeout(self._limits.job_timeout)
        try:
            async with deadline:
                await self._ingest(claim, target, ends=deadline.when())
        except TimeoutError:
            if not deadline.expired():
                raise
            raise IngestionRetryableError(
                f"Ingesting this file took longer than {int(self._limits.job_timeout)} seconds."
            ) from None

    async def _ingest(self, claim: _Claim, target: _Target, *, ends: float | None = None) -> None:
        # Held to the user who attached the file from before it is read: text read as one user's is
        # never embedded or published as another's.
        acting = target.acting = await self._embedder.identify(claim.api_key_id, target.workspace_id, claim.user_id)
        await self._pin_model(target)
        source = await self._cut(claim, target, FileScope(acting.user_id, target.workspace_id))
        await self._bring_in(claim, target, source, ends=ends)
        # Checked again before publishing: the key may have been revoked or lost a scope or its
        # owner since the last embedding call.
        await self._embedder.confirm(acting)
        await self._complete(claim, target, source)

    async def _bring_in(self, claim: _Claim, target: _Target, source: _Source, *, ends: float | None) -> None:
        """Embed and write every passage the checkpoint does not say is written."""
        target.fingerprint = _fingerprint(source.fingerprint, target)
        offset = 0
        checkpoint = claim.checkpoint or {}
        if checkpoint.get("fingerprint") == target.fingerprint:
            offset = claim.next_ordinal
            target.usage_bytes = int(checkpoint.get("usage_bytes", 0))
            target.marker = checkpoint.get("marker")
            unchecked = await self._recorded_from(claim, target, offset)
        else:
            unchecked = await self._recorded_from(claim, target, 0)
            if unchecked or checkpoint.get("next_ordinal"):
                await self._start_over(claim, target)
                unchecked = {}
        await self._reach_database(claim, target)
        while offset < source.count:
            batch = await source.pieces(offset, min(offset + self._limits.batch, source.count))
            cut = _whole_passages(_fitting(target, batch), self._limits.batch)
            end = cut[-1].chunk.ordinal + 1
            batch = [piece for piece in batch if piece.chunk.ordinal < end]
            pieces = await self._embed(claim, target, cut)
            await asyncio.to_thread(_check_vectors, target, pieces)
            if not target.pinned:
                pieces = await self._pin(claim, target, source.fingerprint, batch, pieces)
            if self._cut_otherwise(claim, target, pieces, unchecked):
                await self._start_over(claim, target)
                unchecked = {}
                if offset > 0:
                    offset = target.usage_bytes = 0
                    continue
            await self._ensure_collection(claim, target, len(pieces[0][1]))
            await self._write(claim, target, pieces, source.filename)
            offset = end
        await self._until_searchable(claim, target, ends)

    async def _cut(self, claim: _Claim, target: _Target, scope: FileScope) -> _CutFile:
        """The text goes when this returns rather than being held while every chunk is embedded."""
        filename, data, mime_type = await self._read(claim.file_id, scope)
        extracted = await self._extract(claim, data, mime_type, filename)
        del data
        if extracted.detail == "truncated":
            # Indexing only the start would show the file completed with its end missing from every
            # search.
            raise IngestionRefusedError("invalid_file", _TRUNCATED.get(extracted.limit or "text", _TRUNCATED["text"]))
        if not extracted.ok:
            raise _extraction_refusal(extracted.detail)
        limit = self._limits.max_chunks

        def cut() -> tuple[list[Chunk], str]:
            text = extracted.text
            chunks = chunk_text(text, max_tokens=target.max_tokens, overlap_tokens=target.overlap_tokens)
            return list(islice(chunks, limit + 1)), hashlib.sha256(text.encode()).hexdigest()

        chunks, text_hash = await asyncio.to_thread(cut)
        if not chunks:
            raise IngestionRefusedError("unsupported_file", "No text could be extracted from this file.")
        if len(chunks) > limit:
            raise IngestionRefusedError(
                "invalid_file", f"The file makes more than {limit} chunks, the most this deployment ingests per file."
            )
        return _CutFile(chunks, text_hash, filename)

    async def _pin_model(self, target: _Target) -> None:
        """A pinned store checks its pin still reaches itself, so a changed alias, policy or catalog
        entry cannot put a second model's vectors in it.
        """
        assert target.acting is not None
        if target.pinned:
            if await self._embedder.resolve(target.acting, target.model) != target.model:
                raise _pin_lost(target)
            return
        reached = await self._embedder.resolve(target.acting, target.model)
        if reached is None:
            raise IngestionRefusedError(
                "server_error", f"The store's embedding model {target.model} does not resolve on this deployment."
            )
        target.model = reached

    async def _pin(
        self,
        claim: _Claim,
        target: _Target,
        text_hash: str,
        batch: Sequence[_Piece],
        pieces: list[tuple[_Piece, list[float]]],
    ) -> list[tuple[_Piece, list[float]]]:
        """The pin is conditional: if another file pinned another model first, this batch is
        embedded again with that one.
        """
        async with self._tx() as repos:
            await self._held(repos, claim, target)
            await repos.stores.pin_embedding_target(claim.store_id, target.model)
            store = await repos.stores.by_id(claim.store_id)
        if store is None or store.embedding_target is None:
            raise _Lost
        target.pinned = True
        if store.embedding_target == target.model:
            return pieces
        logger.info("Vector store %s was pinned to another embedding model first; embedding with it", claim.store_id)
        target.model = store.embedding_target
        target.text_limit = store.embedding_text_limit
        await self._pin_model(target)
        target.fingerprint = _fingerprint(text_hash, target)
        again = await self._embed(claim, target, _fitting(target, batch))
        await asyncio.to_thread(_check_vectors, target, again)
        return again

    async def _start_over(self, claim: _Claim, target: _Target) -> None:
        """Chunks of the earlier generation stay until this one completes or the retention sweep
        runs, and search never counts them.
        """
        target.generation = await self._drop_checkpoint(claim)
        logger.info("Ingestion of file %s starts over: its earlier chunks were cut otherwise", claim.file_id)

    async def _drop_checkpoint(self, claim: _Claim) -> uuid.UUID:
        generation = uuid.uuid4()
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is None:
                raise _Lost
            await self._settle(repos, claim, {"checkpoint": {"claim": claim.attempt}, "generation": generation})
        return generation

    async def _recorded_from(self, claim: _Claim, target: _Target, ordinal: int) -> dict[int, set[str]]:
        """The chunk ids earlier attempts recorded in this generation past the checkpoint, any of
        which may be in the database or still land there.
        """
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is None:
                raise _Lost
            recorded = await repos.chunks.ids_from_ordinal(claim.store_id, claim.file_id, target.generation, ordinal)
        by_ordinal: dict[int, set[str]] = {}
        for chunk_id, at in recorded:
            by_ordinal.setdefault(at, set()).add(chunk_id)
        return by_ordinal

    def _cut_otherwise(
        self,
        claim: _Claim,
        target: _Target,
        pieces: Sequence[tuple[_Piece, list[float]]],
        unchecked: dict[int, set[str]],
    ) -> bool:
        """Whether writing ``pieces`` would leave a chunk both whole and in parts, or in two splits:
        the embedding model may take whole what it refused before.
        """
        cut: dict[int, set[str]] = {}
        for piece, _vector in pieces:
            cut.setdefault(piece.chunk.ordinal, set()).add(self._id_of(claim, target, piece))
        return any(ordinal in unchecked and unchecked[ordinal] != ids for ordinal, ids in cut.items())

    def _id_of(self, claim: _Claim, target: _Target, piece: _Piece) -> str:
        return self.chunk_id(
            claim.store_id, claim.file_id, target.generation, target.index_version, piece.chunk.ordinal, piece.part
        )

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
                async with asyncio.timeout(_READ_SECONDS):
                    data = await files.read_bytes(staged)
            except Exception as exc:
                logger.warning("Could not read file %s for ingestion: %s", file_id, type(exc).__name__)
                raise IngestionRetryableError("The file's bytes could not be read.") from None
        return record.filename, data, record.mime_type

    async def _reach_database(self, claim: _Claim, target: _Target) -> None:
        """A pre-generation collection gets its index here, since a database may refuse to filter on
        a key it does not index.
        """
        await self._still_current(claim, target)
        try:
            async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                if not target.collection_created:
                    await client.probe()
                    return
                try:
                    await client.ensure_indexes(target.collection, [FILE_ID_KEY, GENERATION_KEY])
                except NotFoundError:
                    # Only the collection lookup may say so: a not-found elsewhere is about the
                    # server.
                    raise _collection_missing() from None
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            raise self._database_failure(exc) from None

    async def _extract(
        self, claim: _Claim, data: bytes, mime_type: str, filename: str | None
    ) -> file_extractors.ExtractionResult:
        """A time-limited attempt leaves its extraction thread running, so a retry waits for that
        thread instead of running beside it.
        """
        key = (claim.store_id, claim.file_id)
        while (earlier := _EXTRACTING.get(key)) is not None and not earlier.done():
            over = asyncio.wrap_future(earlier)
            over.add_done_callback(lambda done: done.cancelled() or done.exception())
            await asyncio.wait({over})
        return await asyncio.wrap_future(_start_extraction(self._limits.concurrency, key, data, mime_type, filename))

    async def _embed(self, claim: _Claim, target: _Target, pieces: list[_Piece]) -> list[tuple[_Piece, list[float]]]:
        """The claim is checked before admission so a lost claim reserves nothing, and as the call
        is sent, since admission can wait and each call is billed.
        """
        assert target.acting is not None
        if (most_bytes := _limits_of(target).max_text_bytes) is not None:
            pieces = [part for piece in pieces for part in piece.fitting(most_bytes)]
        most = self._limits.batch
        if len(pieces) > most:
            calls = [pieces[start : start + most] for start in range(0, len(pieces), most)]
            return [embedded for call in calls for embedded in await self._embed(claim, target, call)]
        await self._may_spend(claim, target)
        try:
            vectors = await _detachable(
                self._embedder.embed(
                    target.acting,
                    target.model,
                    [piece.text for piece in pieces],
                    target.country,
                    target.requested_dimension,
                    before_sending=partial(self._may_spend, claim, target),
                    billed=partial(self._billed, claim.reindex_id),
                )
            )
        except EmbeddingTargetMovedError:
            if target.pinned:
                raise _pin_lost(target) from None
            raise IngestionRetryableError("The store's embedding model name was pointed elsewhere mid-file.") from None
        except EmbeddingInputTooLongError:
            if len(pieces) > 1:
                middle = len(pieces) // 2
                return [
                    *await self._embed(claim, target, pieces[:middle]),
                    *await self._embed(claim, target, pieces[middle:]),
                ]
            halves = pieces[0].halves()
            if halves is None:
                raise TextRefusedError("invalid_file", _TOO_LONG) from None
            return [*await self._embed(claim, target, [halves[0]]), *await self._embed(claim, target, [halves[1]])]
        if len(vectors) != len(pieces):
            raise IngestionRetryableError("The embedding model answered with the wrong number of vectors.")
        return list(zip(pieces, vectors, strict=True))

    async def _still_current(self, claim: _Claim, target: _Target) -> None:
        """Locks are released before the call goes out, so one just checked can still land after a
        removal; the removal's leftovers record covers it.
        """
        async with self._tx() as repos:
            await self._held(repos, claim, target)

    async def _may_spend(self, claim: _Claim, target: _Target) -> None:
        """Whether to send, and pay for, another embedding call."""
        await self._still_current(claim, target)

    async def _billed(self, reindex_id: str | None, cost: Decimal | None) -> None:
        """Adds a call to its re-index's total. The usage row is what was charged, so failing to is no reason to lose
        vectors already paid for.
        """
        if reindex_id is None or cost is None:
            return
        try:
            async with self._tx() as repos:
                await repos.reindexes.add_cost(reindex_id, cost)
        except DATABASE_ERRORS as exc:
            logger.warning("Re-index %s is missing a cost of %s: %s", reindex_id, cost, describe_database_error(exc))

    async def _ensure_collection(self, claim: _Claim, target: _Target, dimension: int) -> None:
        """Creating a collection is idempotent in any-vector, so two files finding none create the
        same one; recording it is conditional.
        """
        _check_dimension(target, dimension)
        if target.collection_created:
            return

        await self._still_current(claim, target)
        await self._settle_collection(claim, target)
        try:
            async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                await client.create_collection(
                    target.collection, dimension=dimension, indexed_keys=[FILE_ID_KEY, GENERATION_KEY]
                )
        except _PERMANENT_DATABASE_ERRORS:
            raise _collection_mismatch() from None
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            if failure_tag(exc) == "region_refused" and target.database.region is not None:
                async with self._tx() as repos:
                    await repos.stores.release_region(claim.store_id, target.collection, target.database.region)
            raise self._database_failure(exc) from None
        # Set before it is recorded, so a store deleted meanwhile has this collection dropped.
        target.collection_created = True
        target.created_here = True
        try:
            moved = not await self._same_account(target)
        except (IngestionRefusedError, IngestionRetryableError):
            await self._leave_to_a_removal(claim, target)
            raise
        if moved:
            raise await self._moved(claim, target)
        async with self._tx() as repos:
            # Before the store, as every other writer locks them.
            moved = await self._new_database(repos, target, lock=True) is not None
            # Recorded whatever became of this file, since a file removed meanwhile still leaves the
            # collection in a store that goes on.
            store, _row, job = await self._hold(repos, claim)
            recorded = False
            if store is not None and store.removing_at is None and not moved and self._uses(store, target):
                recorded = await repos.stores.record_collection(claim.store_id, target.collection, dimension)
                store = await repos.stores.by_id(claim.store_id)
                moved = store is not None and store.collection_name != target.collection
        if moved:
            raise await self._moved(claim, target)
        if job is None or store is None:
            raise _Lost
        if not self._uses(store, target):
            raise _IndexMoved
        if store.embedding_dimension != dimension:
            raise _collection_mismatch()
        if recorded:
            logger.info("Created the collection of vector store %s with dimension %d", claim.store_id, dimension)
        target.dimension = dimension

    async def _settle_collection(self, claim: _Claim, target: _Target) -> None:
        """One name and region for all of a store's files. Two that each made the collection in another region's index
        would leave searches seeing one of them, and one made with a former key must never be taken up again."""
        asked = region_of(target.database)
        if asked is None:
            return
        async with self._units() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            revision = None
            if target.database.connection_id is not None:
                if await self._new_database(repos, target, lock=True) is not None:
                    raise _connection_changed()
                connection = await repos.connections.for_workspace(target.workspace_id)
                revision = None if connection is None else connection.revision
            store, given_up = await repos.stores.settle_collection(claim.store_id, revision=revision, region=asked)
            if store is None:
                raise _Lost
            if not self._uses(store, target):
                raise _IndexMoved
            if given_up is not None:
                # A worker that stopped may have made it. The key there is now is for the same account: one that may
                # not be had the store moved off before it was saved.
                await self._stage_abandoned(uow, claim, target, given_up)
            target.collection = store.collection_name
            target.database = replace(target.database, region=store.collection_region or asked)

    async def _new_database(
        self, repos: VectorStoreRepositories, target: _Target, *, lock: bool = False
    ) -> ResolvedDatabase | None:
        """The connection's database when its key is no longer the attempt's. Only a hosted provider's key says which
        account is meant. ``lock`` holds the connection, so the key cannot change before what was made is recorded.
        """
        if target.database.connection_id is None or fixed_address(target.database.provider) is None:
            return None
        connections = repos.connections
        read = connections.for_workspace_locked if lock else connections.for_workspace
        connection = await read(target.workspace_id)
        if connection is None:
            return None
        try:
            current = tenant_database(self._config, connection, use_recorded_capabilities=False)
        except _CONFIGURATION_ERRORS:
            raise _unconfigured() from None
        return None if same_database(current, target.database) else current

    async def _same_account(self, target: _Target) -> bool:
        """Whether the connection still leads to the collection just made. A new key that sees it is for the same
        account, and is the one used from here on.
        """
        async with self._tx() as repos:
            current = await self._new_database(repos, target)
        if current is None:
            return True
        try:
            async with opened(self._databases, current, deadline=CLEANUP_SECONDS) as client:
                await client.describe_collection(target.collection)
        except NotFoundError:
            return False
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            raise self._database_failure(exc) from None
        target.database = current
        return True

    async def _moved(self, claim: _Claim, target: _Target) -> IngestionRetryableError:
        target.collection_created = target.created_here = False
        await self._leave_to_a_removal(claim, target)
        return _connection_changed()

    async def _leave_to_a_removal(self, claim: _Claim, target: _Target) -> None:
        """Never dropped here: another worker may have recorded the collection. Otherwise the store takes another
        name first, so nothing can be writing to this one by the time it is dropped."""
        async with self._units() as uow, uow:
            repos = VectorStoreRepositories.on(uow)
            if not await repos.stores.abandon_collection(claim.store_id, target.collection):
                return
            if await repos.stores.by_id(claim.store_id) is None and not await repos.leftovers.drops_collection(
                claim.store_id, target.collection
            ):
                return  # Forgotten, so its data stays.
            await self._stage_abandoned(uow, claim, target, target.collection)

    async def _stage_abandoned(self, uow: UnitOfWork, claim: _Claim, target: _Target, collection: str) -> None:
        organization_id = await WorkspaceRepository(uow).get_organization_id(target.workspace_id)
        if organization_id is None:
            logger.warning("The collection of vector store %s was left behind: its workspace is gone", claim.store_id)
            return
        now = self._clock()
        await stage_abandoned_collection(
            VectorStoreRepositories.on(uow),
            workspace_id=target.workspace_id,
            organization_id=organization_id,
            store_id=claim.store_id,
            collection=collection,
            now=now,
            late_until=now + late_writes_window(self._config),
            database=kept_values(target.database),
        )

    async def _write(
        self, claim: _Claim, target: _Target, pieces: Sequence[tuple[_Piece, list[float]]], filename: str | None
    ) -> None:
        ids = [self._id_of(claim, target, piece) for piece, _vector in pieces]
        points = [
            Point(
                id=point_id,
                vector=vector,
                text=piece.text,
                metadata={
                    **target.attributes,
                    FILE_ID_KEY: claim.file_id,
                    GENERATION_KEY: str(target.generation),
                    "vector_store_id": claim.store_id,
                    "chunk_index": piece.chunk.ordinal,
                    **({"chunk_part": piece.part} if piece.part else {}),
                    "start_char": piece.start,
                    "end_char": piece.end,
                    **({"filename": filename} if filename else {}),
                },
            )
            for point_id, (piece, vector) in zip(ids, pieces, strict=True)
        ]
        # The write and its records run to the end when the time limit or shutdown stops the
        # attempt, so a landed batch is not embedded and paid for again.
        await _settled(self._write_and_record(claim, target, pieces, ids, points))

    async def _write_and_record(
        self,
        claim: _Claim,
        target: _Target,
        pieces: Sequence[tuple[_Piece, list[float]]],
        ids: list[str],
        points: list[Point],
    ) -> None:
        # Ids are recorded before the write under this claim's fence, so a cleanup by id finds every
        # chunk that can reach the database.
        async with self._tx() as repos:
            _store, _row, job = await self._held(repos, claim, target)
            await repos.chunks.record(
                claim.store_id,
                claim.file_id,
                target.index_version,
                target.generation,
                [(point_id, piece.chunk.ordinal) for point_id, (piece, _vector) in zip(ids, pieces, strict=True)],
            )
            if (job.checkpoint or {}).get("fingerprint") != target.fingerprint:
                # Stored with the first ids: without it, an attempt after the file's attributes
                # changed could not tell that those chunks hold the old ones.
                await self._settle(
                    repos,
                    claim,
                    {"checkpoint": self._checkpoint(claim, target, pieces[0][0].chunk.ordinal, usage_bytes=0)},
                )
        target.written.extend(ids)
        step = min(_limits_of(target).upsert_batch, max(1, _WRITE_VALUES // len(points[0].vector)))
        for start in range(0, len(points), step):
            await self._upsert(claim, target, points[start : start + step])
        chunks = {piece.chunk.ordinal: piece.chunk for piece, _vector in pieces}
        usage_bytes = target.usage_bytes + sum(len(chunk.text.encode()) for chunk in chunks.values())
        async with self._tx() as repos:
            if (await self._hold(repos, claim))[2] is None:
                raise _Lost
            await self._settle(
                repos,
                claim,
                {
                    "checkpoint": self._checkpoint(
                        claim, target, pieces[-1][0].chunk.ordinal + 1, usage_bytes=usage_bytes
                    ),
                    "heartbeat_at": self._clock(),
                },
            )
        target.usage_bytes = usage_bytes
        target.advanced = True

    @staticmethod
    def _checkpoint(claim: _Claim, target: _Target, next_ordinal: int, *, usage_bytes: int) -> dict[str, Any]:
        return {
            "claim": claim.attempt,
            "index_version": target.index_version,
            "next_ordinal": next_ordinal,
            "fingerprint": target.fingerprint,
            "usage_bytes": usage_bytes,
            "marker": target.marker,
        }

    async def _upsert(self, claim: _Claim, target: _Target, points: list[Point]) -> None:
        """A try that failed without a refusal may still land later, so it leaves the attempt unsure
        for good (``_Target.unsure``).
        """
        for attempt in range(len(_WRITE_RETRY_WAITS) + 1):
            await self._still_current(claim, target)
            target.sending = True
            try:
                async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                    target.marker = await client.upsert(target.collection, points)
                target.sending = False
                return
            except _NOTHING_IN_FLIGHT as exc:
                target.sending = False
                raise self._database_failure(exc) from None
            except NotFoundError:
                target.sending = False
                await self._still_current(claim, target)
                raise _collection_missing() from None
            except (AnyVectorError, TimeoutError) as exc:
                target.unsure = True
                if attempt == len(_WRITE_RETRY_WAITS):
                    raise self._database_failure(exc) from None
                logger.warning("Vector database write failed during ingestion, trying again: %s", failure_tag(exc))
                await asyncio.sleep(_WRITE_RETRY_WAITS[attempt])

    async def _until_searchable(self, claim: _Claim, target: _Target, ends: float | None) -> None:
        """Never fails the file: every chunk is written, and the database's reads catch up by themselves."""
        if target.marker is None:
            return
        now = asyncio.get_running_loop().time()
        # Half of what the attempt has left, so waiting never costs it the time to complete.
        within = _SEARCHABLE_SECONDS if ends is None else min(_SEARCHABLE_SECONDS, max(0.0, (ends - now) / 2))
        wait = _FIRST_SEARCHABLE_WAIT
        try:
            async with opened(self._databases, target.database, deadline=within) as client:
                while not await self._is_searchable(client, target.collection, target.marker):
                    await _pause(wait)
                    wait = min(wait * 2, _LONGEST_SEARCHABLE_WAIT)
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            logger.warning(
                "Completing file %s of vector store %s before searches were seen to find it: %s",
                claim.file_id,
                claim.store_id,
                failure_tag(exc),
            )

    @staticmethod
    async def _is_searchable(client: AnyVector, collection: str, marker: str) -> bool:
        try:
            return await client.is_searchable(collection, marker)
        except AnyVectorError as exc:
            if failure_tag(exc) not in _PASSING_FAILURES:
                raise
            return False

    async def _complete(self, claim: _Claim, target: _Target, source: _CutFile) -> None:
        async with self._tx() as repos:
            _store, row, _job = await self._held(repos, claim, target)
            await repos.files.change(
                row,
                {
                    "status": VectorStoreFileStatus.COMPLETED,
                    "last_error_code": None,
                    "last_error_message": None,
                    "chunk_count": source.count,
                    "usage_bytes": source.usage_bytes,
                    "index_version": target.index_version,
                    "published_generation": target.generation,
                },
            )
            await repos.files.publish(
                row,
                index_version=target.index_version,
                generation=target.generation,
                chunk_count=row.chunk_count,
                usage_bytes=row.usage_bytes,
            )
            await self._settle(
                repos,
                claim,
                {"status": VectorStoreJobStatus.SUCCEEDED, "last_error": None, "updated_at": self._clock()},
            )
            # Of this index alone: another one's chunks may be what it serves.
            superseded = await repos.chunks.written(
                claim.store_id,
                claim.file_id,
                besides=await repos.files.served_generations(claim.store_id, claim.file_id),
                index_version=target.index_version,
            )
        self._OUTCOMES.labels(outcome="completed").inc()
        if superseded:
            await self._delete_chunks(claim, target, superseded)
        logger.info("Ingested file %s into vector store %s: %d chunks", claim.file_id, claim.store_id, source.count)

    def _database_failure(self, exc: AnyVectorError | ValueError | TimeoutError) -> Exception:
        if isinstance(exc, _PERMANENT_DATABASE_ERRORS):
            return _collection_mismatch()
        if isinstance(exc, _CONNECTION_ERRORS) or (isinstance(exc, ProviderError) and exc.tag in ACCOUNT_FAILURES):
            logger.warning("Vector database refused ingestion's connection: %s", failure_tag(exc))
            return IngestionRefusedError(
                "server_error",
                f"The store's vector database connection needs fixing ({failure_reason(exc)}).",
                resumable=True,
                reason=VectorStoreReindexReason.VECTOR_DATABASE,
            )
        if isinstance(exc, ValueError):
            return IngestionRefusedError(
                "server_error",
                "The vector database refused the chunks.",
                reason=VectorStoreReindexReason.VECTOR_DATABASE,
            )
        logger.warning("Vector database call failed during ingestion: %s", failure_tag(exc))
        busy = isinstance(exc, ProviderError) and exc.tag == "busy"
        return (DatabaseBusyError if busy else IngestionRetryableError)(
            f"The vector database could not be written to ({failure_reason(exc)}).",
            reason=VectorStoreReindexReason.VECTOR_DATABASE,
        )

    async def _refused(self, claim: _Claim, target: _Target | None, exc: IngestionRefusedError) -> None:
        await self._fail(claim, target, exc.code, exc.message, keep=exc.resumable)

    async def _retry_or_fail(self, claim: _Claim, target: _Target | None, exc: IngestionRetryableError) -> None:
        if await self._spent(claim) >= self._limits.max_attempts:
            await self._fail(claim, target, "server_error", exc.message, keep=True)
            return
        await self._try_later(claim, target, exc.message)

    async def _try_later(self, claim: _Claim, target: _Target | None, message: str) -> None:
        try:
            async with self._tx() as repos:
                _store, _row, job = await self._hold(repos, claim)
                if job is None:
                    raise _Lost
                await self._settle(
                    repos,
                    claim,
                    {
                        "status": VectorStoreJobStatus.QUEUED,
                        "run_after": self._clock() + _backoff(job.attempts - job.uncounted_attempts),
                        "claimed_by": None,
                        "heartbeat_at": None,
                        "last_error": message[:1024],
                        "updated_at": self._clock(),
                    },
                )
        except _Lost:
            await self._on_lost(claim, target)
            return
        self._OUTCOMES.labels(outcome="retried").inc()
        logger.info("Ingestion of file %s will be retried (attempt %d failed)", claim.file_id, claim.attempt)

    async def _fail(
        self, claim: _Claim, target: _Target | None, code: str, message: str, *, keep: bool = False
    ) -> None:
        """A failure that keeps its chunks sets their deadline whenever any are recorded; if cleanup
        fails, the chunk ids stay recorded.
        """
        removed = False
        if not keep and target is not None:
            try:
                await self._drop_checkpoint(claim)
            except _Lost:
                await self._on_lost(claim, target)
                return
            removed = await self._delete_file_chunks(claim, target)
        now = self._clock()
        async with self._tx() as repos:
            store, row, job = await self._hold(repos, claim)
            if job is None or row is None:
                lost = True
            else:
                lost = False
                if removed:
                    await repos.chunks.forget_generations(
                        claim.store_id, claim.file_id, _settled_generations(claim, target)
                    )
                if store is not None and target is not None and not self._uses(store, target):
                    # The model the store has now may take what the former one refused.
                    await repos.jobs.release(claim.job_id, claim.attempt, now)
                    return
                checkpoint: dict[str, Any] | None = None
                kept_chunks = kept_bytes = 0
                holds_chunks = bool(await repos.chunks.generations_for_file(claim.store_id, claim.file_id))
                if keep:
                    checkpoint = {**(job.checkpoint or {}), "resumable": True}
                    kept_chunks = int(checkpoint.get("next_ordinal", 0))
                    kept_bytes = int(checkpoint.get("usage_bytes", 0))
                shown = message
                if kept_chunks:
                    shown = (
                        f"{message} The chunks already embedded are kept for {self._limits.kept_for.days} days: "
                        "attach the file again to carry on."
                    )
                elif keep:
                    shown = f"{message} Attach the file again to try once more."
                await repos.files.change(
                    row,
                    {
                        "status": VectorStoreFileStatus.FAILED,
                        "last_error_code": code,
                        "last_error_message": shown[:1024],
                        "chunk_count": kept_chunks,
                        "usage_bytes": kept_bytes,
                    },
                )
                await self._settle(
                    repos,
                    claim,
                    {
                        "status": VectorStoreJobStatus.FAILED,
                        "last_error": message[:1024],
                        "checkpoint": checkpoint,
                        "kept_until": now + self._limits.kept_for if keep and holds_chunks else None,
                        "updated_at": now,
                    },
                )
        if lost:
            await self._on_lost(claim, target)
            return
        self._OUTCOMES.labels(outcome="failed").inc()
        logger.info("Ingestion of file %s in vector store %s failed: %s", claim.file_id, claim.store_id, code)

    async def remove_once(self) -> bool:
        return await self._removals.run_one()

    async def any_unremoved(self) -> bool:
        async with self._tx() as repos:
            return await repos.leftovers.any_left()

    async def sweep_kept(self) -> bool:
        """The job stops being resumable in the same step that picks it, checked under the job's
        lock by a resume, so the two cannot both proceed.
        """
        now = self._clock()
        self._kept_skipped = {database: until for database, until in self._kept_skipped.items() if until > now}
        async with self._tx() as repos:
            # In a transaction of its own: on SQLite a lock taken after a read in the same one can be refused.
            due = await repos.jobs.next_kept_due(now, passing_over=self._kept_skipped)
        if due is None:
            return False
        job_id, store_id, file_id = due
        assert file_id is not None
        async with self._tx() as repos:
            # Lock the file, then the job, as a resume does: the other way round the two can
            # deadlock.
            row = await repos.files.in_store_locked(store_id, file_id)
            job = await repos.jobs.locked(job_id)
            if (
                job is None
                or job.status != VectorStoreJobStatus.FAILED
                or job.kept_until is None
                or job.kept_until > now
            ):
                return True
            claim = self._claim_of(job)
            store = await repos.stores.by_id(claim.store_id)
            if store is None or row is None:
                await repos.jobs.change(job, {"kept_until": None, "checkpoint": None})
                return True
            connection_id = store.connection_id
            not_resumable = {**(job.checkpoint or {}), "resumable": False}
            await repos.jobs.change(job, {"kept_until": now + timedelta(days=1), "checkpoint": not_resumable})
            await repos.files.change(
                row,
                {
                    "chunk_count": 0,
                    "usage_bytes": 0,
                    "last_error_message": (
                        f"{job.last_error or 'Ingestion failed.'} The chunks kept for it are past their "
                        f"{self._limits.kept_for.days} days and are being deleted: remove the file and attach it "
                        "again to ingest it."
                    )[:1024],
                },
            )
            # Read with the job, while the attachment is still the one that failed: a re-attached
            # file records generations this sweep must never delete.
            served = await repos.files.served_generations(claim.store_id, claim.file_id)
            written = await repos.chunks.written(claim.store_id, claim.file_id, besides=served)
            last_index = int((claim.checkpoint or {}).get("index_version", store.index_version))
            written.setdefault(last_index, WrittenChunks()).generations.add(claim.generation)
            try:
                database = await self._database_of(repos, store)
            except IngestionRefusedError:
                target = None
            else:
                target = _Target(
                    workspace_id=store.workspace_id,
                    database=database,
                    collection=store.collection_name,
                    collection_created=store.collection_created,
                    model=store.embedding_model,
                    model_name=store.embedding_model,
                    dimension=store.embedding_dimension,
                    index_version=store.index_version,
                    attributes={},
                    max_tokens=0,
                    overlap_tokens=0,
                    generation=claim.generation,
                )
        # With no target no database was called, so nothing is known of the one the other stores use.
        failure = None if target is None else await self._delete_chunks(claim, target, written)
        if target is None or failure is not None:
            if failure in DATABASE_WIDE:
                self._kept_skipped[connection_id] = self._clock() + _KEPT_SKIP
            logger.warning("Could not delete the kept chunks of file %s; trying again later", claim.file_id)
            return True
        async with self._tx() as repos:
            row = await repos.files.in_store_locked(claim.store_id, claim.file_id)
            current = await repos.jobs.locked(claim.job_id)
            if (
                row is not None
                and current is not None
                and current.status == VectorStoreJobStatus.FAILED
                and current.kept_until is not None
            ):
                await repos.jobs.change(current, {"kept_until": None, "checkpoint": None})
                await repos.files.change(
                    row,
                    {
                        "last_error_message": (
                            f"{current.last_error or 'Ingestion failed.'} The chunks kept for it were deleted after "
                            f"{self._limits.kept_for.days} days: remove the file and attach it again to ingest it."
                        )[:1024],
                    },
                )
        logger.info("Deleted the kept chunks of failed file %s in vector store %s", claim.file_id, claim.store_id)
        return True

    async def _database_of(self, repos: VectorStoreRepositories, store: VectorStore) -> ResolvedDatabase:
        """A store on the deployment's database is written only while that is still the database it
        was created on, so chunks never go elsewhere.
        """
        try:
            if store.connection_id is None:
                database = operator_database(self._config)
                if store.operator_database not in (database.operator_identity, database.operator_address_identity):
                    raise VectorDatabaseUnavailableError("the deployment's vector database has changed")
                return database
            return await self._connection_of(repos, store)
        except WorkspacePostgresDisabledError as exc:
            raise IngestionRefusedError(
                "server_error",
                exc.message,
                resumable=True,
                reason=VectorStoreReindexReason.VECTOR_DATABASE,
                for_the_run=f"{exc.message} Resume the re-index once that is done.",
            ) from None
        except _CONFIGURATION_ERRORS:
            raise _unconfigured() from None

    async def _settle(self, repos: VectorStoreRepositories, claim: _Claim, values: dict[str, Any]) -> None:
        if not await repos.jobs.settle(claim.job_id, claim.attempt, values):
            raise _Lost

    async def _connection_of(self, repos: VectorStoreRepositories, store: VectorStore) -> ResolvedDatabase:
        assert store.connection_id is not None
        connection = await repos.connections.in_workspace(store.connection_id, store.workspace_id)
        if connection is None:
            raise NoVectorDatabaseError
        return tenant_database(self._config, connection, use_recorded_capabilities=True)

    async def _on_lost(self, claim: _Claim, target: _Target | None) -> None:
        """A forgotten store's collection is left untouched, as forgetting promises; a deleted
        store's collection created by this attempt is dropped.
        """
        async with self._tx() as repos:
            if await repos.jobs.get(claim.job_id) is not None:
                logger.info("Ingestion job %s was taken over, or its file is being removed", claim.job_id)
                return
            store_gone = await repos.stores.by_id(claim.store_id) is None
            dropped = (
                store_gone
                and target is not None
                and await repos.leftovers.drops_collection(claim.store_id, target.collection)
            )
        self._OUTCOMES.labels(outcome="cancelled").inc()
        if target is None or not target.collection_created or (store_gone and not dropped):
            return
        if dropped and target.created_here:
            try:
                async with opened(self._databases, target.database, deadline=CLEANUP_SECONDS) as client:
                    await client.drop_collection(target.collection)
            except (AnyVectorError, ValueError, TimeoutError) as exc:
                logger.warning(
                    "Could not drop the collection of deleted vector store %s: %s",
                    claim.store_id,
                    "timeout" if isinstance(exc, TimeoutError) else failure_tag(exc),
                )
            return
        if target.written:
            written = {target.index_version: WrittenChunks({target.generation}, target.written)}
            await self._delete_chunks(claim, target, written)
        logger.info("Ingestion of file %s in vector store %s stopped: it was removed", claim.file_id, claim.store_id)

    async def _delete_file_chunks(self, claim: _Claim, target: _Target) -> bool:
        """Generations are read under the claim's lock, so a re-attached file's new generations and
        a successor's are never among them.
        """
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            written = await repos.chunks.written(
                claim.store_id,
                claim.file_id,
                besides=await repos.files.served_generations(claim.store_id, claim.file_id),
                generation=target.generation if job is None else None,
            )
        here = written.setdefault(target.index_version, WrittenChunks())
        here.generations.add(target.generation)
        here.ids.extend(target.written)
        return await self._delete_chunks(claim, target, written) is None

    async def _delete_chunks(self, claim: _Claim, target: _Target, written: Mapping[int, WrittenChunks]) -> str | None:
        """Each index's chunks from the collection that holds them. A generation is never another
        attachment's or a later attempt's, so a delete that lands late removes nothing that stands. None once
        they are gone, else the tag of the failure that ended it: the database's, or the first of one index.
        """
        names: dict[int, str] = {}
        if any(version != target.index_version for version in written):
            async with self._tx() as repos:
                names = await collections_by_version(repos, claim.store_id)
        first: str | None = None
        for version, chunks in written.items():
            if version != target.index_version:
                if version not in names:
                    first = first or "collection_missing"
                    continue
                collection = names[version]
            elif target.collection_created:
                collection = target.collection
            else:
                continue
            failure = await self._delete_from(claim, target, collection, chunks)
            if failure in DATABASE_WIDE:
                return failure
            first = first or failure
        return first

    async def _delete_from(self, claim: _Claim, target: _Target, collection: str, chunks: WrittenChunks) -> str | None:
        markers = sorted(str(generation) for generation in chunks.generations)
        unique = list(dict.fromkeys(chunks.ids))
        missing = False
        try:
            async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                by_filter = Capability.DELETE_BY_FILTER in await client.capabilities()
                try:
                    if by_filter and markers:
                        await client.ensure_indexes(collection, [FILE_ID_KEY, GENERATION_KEY])
                        await client.delete_where(
                            collection, and_(eq(FILE_ID_KEY, claim.file_id), in_(GENERATION_KEY, markers))
                        )
                    elif not by_filter and unique:
                        await client.delete(collection, unique)
                except NotFoundError:
                    missing = True
        except TimeoutError as exc:
            logger.warning(
                "Deleting the chunks of file %s from vector store %s ran past its deadline; they stay recorded",
                claim.file_id,
                claim.store_id,
            )
            return failure_tag(exc)
        except (AnyVectorError, ValueError) as exc:
            logger.warning(
                "Could not delete the chunks of file %s from vector store %s: %s",
                claim.file_id,
                claim.store_id,
                failure_tag(exc),
            )
            return failure_tag(exc)
        if missing:
            # Deleted only if the store is gone too; a collection missing under a store that remains is not proof.
            async with self._tx() as repos:
                return None if await repos.stores.by_id(claim.store_id) is None else "collection_missing"
        return None


def _settled_generations(claim: _Claim, target: _Target | None) -> list[uuid.UUID]:
    """Empty while a write of this attempt or an earlier one may still land: only the recorded ids
    let the file's removal find it.
    """
    if target is None or target.in_flight or claim.attempt > 1:
        return []
    return [target.generation]
