"""Ingestion: the worker that turns a file attached to a vector store into chunks in the tenant's database.

One queued job per attached file. A worker claims it with a row lock and a
lease, reads the file through the Files domain, extracts its text, cuts it into
chunks, embeds them in batches through the gateway's own embeddings path (billed
to the key that attached the file, as that key's own call would be), and writes
them to the store's collection. Otari's rows record the chunk ids, never their
text.

Every chunk carries a generation (``ingestion_id``), and its id is derived from
the store, the file, the generation, the index version and the chunk's position.
A job's attempts share one generation while each hands over cleanly (a retry, a
shutdown's hand-back, a resume of a failed file), so a later one overwrites what
an earlier one wrote and resumes after its checkpoint. An attempt that may still
have a write in flight (one whose lease ran out and was taken over, or one cut
off mid-write) gives its successor a new generation, so whatever it sends,
however late, lands under its own generation: it can neither overwrite nor
delete the successor's chunks. A file that completes publishes its generation on
its attachment (``published_generation``), which is the only one search will
count; the chunks of every other generation it recorded are deleted then, and
their ids stay recorded until the file is removed, which deletes whatever of
them landed late. Every chunk id is recorded before it is written, so a cleanup
by id reaches every chunk that can exist.

Network calls (the embedding model, the tenant's database, the file store) run
outside every Unit of Work block, so no pooled connection waits on them. Before
anything is embedded the database is checked to answer, so an outage costs no
embedding. A write that fails is tried again in process with the vectors already
paid for, but unless the database refused it outright it may still land later,
so an attempt that then ends unfinished hands the job on under a new generation,
whose every chunk is embedded and billed again. Each batch's chunk ids are
recorded before its write and the job's checkpoint after it, under the job's
lock and only while this worker's claim still holds it, so a later attempt of
the same generation resumes after the last batch written; a write and its record
are let finish for a few seconds when the time limit or shutdown stops the
attempt. A batch that was embedded but whose write never landed is embedded
again, and billed again, by the attempt that retries it. The checkpoint carries
a fingerprint of the text and of how it is cut and embedded, and an attempt that
finds another one starts over from the first chunk under a new generation.

A file that fails on something that may pass (a budget, attempts that ran out, a
connection or configuration someone must fix) keeps its recorded batches, and
attaching it again resumes after them, unless a write may still be in flight
(the worker died on the last try, or a write went unconfirmed): it then starts
from the first chunk. The retention sweep, which only a process running the
worker does, deletes them once ``vector_store_ingestion_kept_chunks_days`` pass
without that. Every other failure deletes what the job wrote. Kept chunks look
like any other in the database: only Otari's rows say their job did not succeed.
A delete that fails, runs past the operation deadline the routes use or finds
the collection missing while the store remains is taken as not done, and the
chunk ids stay recorded.

Every write to a job is fenced on the claim's attempt number, so a worker whose
lease was taken over cannot overwrite the new claim's rows; the generation keeps
it off the new claim's chunks.

The worker takes its locks in the domain's written order (see ``_service``): the
store, then the attachment, then the job. Every call to the tenant's database
runs under the same deadline and bounded client close as the routes'.

A job whose row disappears was cancelled by a delete: its file was removed (the
job goes with it) or its store deleted or forgotten. The worker stops and, best
effort, deletes what its own attempt wrote, or drops a collection it created for
a store that was deleted; a forgotten store's collection is left alone. A write
that lands after that stays in the tenant's database: the removal recorded what
it could be (``vector_store_leftovers``), but nothing reads that record yet, and
repeating the removal does not clean it up, since the attachment is gone.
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
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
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
    ProviderMetadata,
    UnsupportedProviderError,
    and_,
    eq,
    in_,
)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import FileNotServedError
from gateway.exceptions.shared_exceptions import SecretBoxUnavailableTenancyError
from gateway.exceptions.vector_stores_exceptions import NoVectorDatabaseError, VectorDatabaseUnavailableError
from gateway.log_config import logger
from gateway.metrics import REGISTRY, Counter
from gateway.models.vector_stores import (
    VectorStore,
    VectorStoreFile,
    VectorStoreFileStatus,
    VectorStoreJob,
    VectorStoreJobStatus,
)
from gateway.repositories.vector_stores import VectorStoreRepositories
from gateway.schemas.vector_stores import DEFAULT_CHUNK_OVERLAP_TOKENS, DEFAULT_MAX_CHUNK_SIZE_TOKENS
from gateway.services import file_extractors
from gateway.services.files import FileScope, StagedFile
from gateway.services.vector_stores._chunking import CHUNKER_VERSION, Chunk, chunk_text
from gateway.services.vector_stores._database import (
    CLEANUP_SECONDS,
    OPERATION_SECONDS,
    ResolvedDatabase,
    VectorDatabaseOpener,
    failure_reason,
    failure_tag,
    opened,
    operator_database,
    tenant_database,
)

# The metadata key every chunk carries, which a file's deletion filters on (as the routes' FILE_ID_KEY).
_FILE_ID_KEY = "file_id"
# The metadata key holding the chunk's generation.
GENERATION_KEY = "ingestion_id"
# The keys ingestion writes on every chunk, which a file attribute of the same name does not replace.
_RESERVED_KEYS = frozenset(
    {_FILE_ID_KEY, GENERATION_KEY, "vector_store_id", "chunk_index", "chunk_part", "start_char", "end_char", "filename"}
)
# What any-vector takes as a metadata key.
_METADATA_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The namespace a chunk id is derived in. Fixed: changing it would orphan every chunk already written.
_CHUNK_NAMESPACE = uuid.UUID("6f1d2f0e-7a3b-4c51-9a55-3b8f0c2d9e41")
# The first wait before a retry and the longest; each retry waits four times the one before.
_FIRST_BACKOFF = timedelta(seconds=15)
_MAX_BACKOFF = timedelta(minutes=15)
# Seconds between the tries of one write in process, with the vectors already paid for.
_WRITE_RETRY_WAITS: tuple[float, ...] = (1.0, 4.0)
# The longest a file's bytes may take to arrive from the file store, before the attempt is retried.
_READ_SECONDS = 300.0
# The most vector values one call to the tenant's database carries. Encoding them holds the event loop the API also
# runs on, about 30 ms for this many.
_WRITE_VALUES = 100_000
# A chunk the model refuses as too long is cut in two until its parts fit, down to this many characters and
# at most this many halvings (16 parts), past which the file fails as holding text the model cannot take.
_MIN_SPLIT_CHARS = 32
_MAX_SPLIT_DEPTH = 4
# Refusals of the database no retry changes.
_PERMANENT_DATABASE_ERRORS: tuple[type[AnyVectorError], ...] = (
    DimensionMismatchError,
    DistanceMismatchError,
    CapabilityNotSupportedError,
)
# Refusals no retry changes until someone fixes the store's database connection.
_CONNECTION_ERRORS: tuple[type[AnyVectorError], ...] = (
    AuthenticationError,
    MissingSettingError,
    UnsupportedProviderError,
)
# What leaves nothing in flight: a refusal, or any-vector's ValueError, raised only before it sends (an answer it
# cannot read is an AnyVectorError).
_NOTHING_IN_FLIGHT: tuple[type[AnyVectorError] | type[ValueError], ...] = (
    ValueError,
    *_PERMANENT_DATABASE_ERRORS,
    *_CONNECTION_ERRORS,
)
# How much longer a stopped attempt lets a write and its record, or the job's ending, run to their end, and
# how long a worker stopped at shutdown then waits for its claim to be handed back; and how long a step still
# running after either is given to unwind once stopped. Together under the bound the app's shutdown gives every
# worker (five seconds), so the hand-back is not cut off and nothing is left inside a transaction. The pool then
# waits up to ``_DRAIN_SECONDS`` more for the steps still unwinding, and says how many it leaves when that runs
# out, so it returns inside that bound rather than being abandoned by it unannounced.
_SETTLE_SECONDS = 2.0
_RELEASE_SECONDS = 2.0
_UNWIND_SECONDS = 0.25
_DRAIN_SECONDS = 0.25
# The threads text is extracted on, one pool per process and size: a time limit cannot stop a thread, so one that
# runs on holds a slot here rather than leaving a new thread for each retry on the loop's shared executor.
_EXTRACTION_POOLS: dict[int, concurrent.futures.ThreadPoolExecutor] = {}
# The extraction still running for a store's file, so a retry waits for it rather than starting a second.
_EXTRACTING: dict[tuple[str, str], concurrent.futures.Future[Any]] = {}
# Held to change ``_EXTRACTING``: an extraction ends on its pool thread while the event loop registers another.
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
    """Queue an extraction on the pool, registered under ``key`` until it ends.

    The queue holds the bytes in a box emptied as soon as the extraction starts or is given up: cancelling a
    queued one leaves its entry in the executor's queue until a thread reaches it, which must not keep a file.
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


# How often a worker sweeps kept chunks that are due.
_SWEEP_EVERY = timedelta(minutes=1)
# The most failed files a busy worker's sweep cleans up before it goes back to ingesting, and the seconds after
# which it starts no other: one whose database hangs takes up to the operation deadline by itself.
_SWEEP_BATCH = 10
_SWEEP_SECONDS = 10.0

INGESTED_FILES = Counter(
    "gateway_vector_store_ingestions",
    "Vector store ingestion jobs a worker finished, by outcome: completed, failed, retried, or cancelled",
    ["outcome"],
    registry=REGISTRY,
)


class IngestionRefusedError(Exception):
    """A refusal retrying cannot change (a budget, a deleted key, an unreadable file). Fails the file now.

    ``code`` is OpenAI's ``last_error.code``; ``message`` is Otari's own words, which the file's caller reads.
    ``resumable`` keeps the chunks already embedded, for a refusal that may pass later (a budget), so that
    attaching the file again carries on after them rather than paying for them again.
    """

    def __init__(self, code: str, message: str, *, resumable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.resumable = resumable


class IngestionRetryableError(Exception):
    """A failure that may pass (a rate limit, an outage). Retried with backoff until attempts run out.

    ``message`` is Otari's own words, recorded on the file if this was the last attempt.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class EmbeddingInputTooLongError(Exception):
    """The embedding model refused an input as longer than it takes. Ingestion cuts it and tries again."""


class EmbeddingTargetMovedError(Exception):
    """The ``instance:model`` asked for reached another model when the call was sent. Nothing was embedded."""


@dataclass(frozen=True)
class ActingKey:
    """The key a file is ingested as, and the user and workspace it is held to."""

    api_key_id: str
    user_id: str
    workspace_id: uuid.UUID


class Embedder(Protocol):
    """Makes embeddings the way a caller's own embeddings request makes them: checked, billed and recorded.

    Every call given an ``ActingKey`` refuses once the key can no longer act, or is another user's or workspace's.

    Raises ``IngestionRefusedError`` for a refusal, ``IngestionRetryableError`` for a failure that may pass and
    ``EmbeddingInputTooLongError`` when an input is longer than the model takes.
    """

    async def resolve(self, acting: ActingKey, model: str) -> str | None:
        """The ``instance:model`` the selector ``model`` reaches for the key's user and workspace, or None."""
        ...

    async def identify(self, api_key_id: str | None, workspace_id: uuid.UUID, user_id: str | None) -> ActingKey:
        """Who the key is, once it is shown able to act in ``workspace_id`` now, and for ``user_id`` when known."""
        ...

    async def confirm(self, acting: ActingKey) -> None:
        """Check the key can still act, for the same user."""
        ...

    async def embed(
        self,
        acting: ActingKey,
        model: str,
        inputs: list[str],
        country: str | None,
        dimensions: int | None = None,
        *,
        before_sending: Callable[[], Awaitable[None]],
    ) -> list[list[float]]:
        """One vector per input, in order, checked against ``country``: the attaching request's.

        ``before_sending`` runs once the call is admitted and its cost reserved. What it raises is raised unchanged,
        with nothing sent, billed or recorded.

        ``model`` is an ``instance:model``, and the call is sent only if it reaches that very model then; otherwise
        it raises ``EmbeddingTargetMovedError``. ``dimensions`` is asked of the model when given; a model that does
        not take it is a refusal.
        """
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
    api_key_id: str | None
    user_id: str | None
    client_country: str | None
    checkpoint: dict[str, Any] | None
    generation: uuid.UUID

    @property
    def next_ordinal(self) -> int:
        """Where the batches recorded by earlier attempts end, in the store's current index or not."""
        return int((self.checkpoint or {}).get("next_ordinal", 0))

    @property
    def spent(self) -> int:
        """The attempts that count against the limit, this one included."""
        return self.attempt - self.uncounted


@dataclass
class _Target:
    """What one job writes to, read once at its start."""

    workspace_id: uuid.UUID
    database: ResolvedDatabase
    collection: str
    collection_created: bool
    # The store's pinned embedding target, or until one is pinned the model name its create request gave.
    model: str
    # The model name its create request gave, which its readers know it by.
    model_name: str
    dimension: int | None
    index_version: int
    attributes: dict[str, Any]
    max_tokens: int
    overlap_tokens: int
    # The generation this attempt writes under: the claim's, until a start over gives it a new one.
    generation: uuid.UUID
    # Who the file was read as, once it is settled.
    acting: ActingKey | None = None
    # The dimension the store's create request named, asked of the model on every call.
    requested_dimension: int | None = None
    pinned: bool = False
    # The ids this attempt sent to be written, and whether this attempt made the collection.
    written: list[str] = field(default_factory=list)
    created_here: bool = False
    # A write or delete is out and not yet answered (``sending``), or one of this attempt's was answered with a
    # failure that is no refusal (``unsure``): it may have landed, or land yet, even after a later try of the same
    # batch is confirmed. Nothing clears ``unsure``. An attempt that ends in flight hands its job on under a new
    # generation, so nothing it wrote can stand beside, or land after, what the next attempt writes.
    sending: bool = False
    unsure: bool = False
    # What the chunks are cut from and with, which a resume must match; and the bytes recorded so far.
    fingerprint: str = ""
    usage_bytes: int = 0

    @property
    def in_flight(self) -> bool:
        return self.sending or self.unsure


@dataclass(frozen=True)
class _Piece:
    """A chunk, or a part of one the model refused whole, as it is embedded and written.

    ``part`` is empty for a whole chunk, and for a part the path of halvings that made it ("0", "01", ...).
    """

    chunk: Chunk
    part: str
    text: str
    start: int
    end: int

    @classmethod
    def whole(cls, chunk: Chunk) -> "_Piece":
        return cls(chunk, "", chunk.text, chunk.start, chunk.end)

    def halves(self) -> "tuple[_Piece, _Piece] | None":
        """The piece cut in two near its middle, on a space where one is near. None when too small to cut."""
        text = self.text
        if len(text) < _MIN_SPLIT_CHARS or len(self.part) >= _MAX_SPLIT_DEPTH:
            return None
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
            _Piece(self.chunk, self.part + "0", left, self.start, self.start + len(left)),
            _Piece(self.chunk, self.part + "1", right, right_start, right_start + len(right)),
        )


class _Lost(Exception):
    """This worker's claim no longer holds the job: it was claimed again, or deleted with its file or store."""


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
    """A file's attributes as chunk metadata: keys any-vector can store and ingestion does not reserve.

    A float that is not finite is dropped: no database stores NaN or infinity as a filterable value.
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
    """The store's database cannot be resolved: none configured, the deployment's changed since the store was
    created, a connection gone, or a key that will not decrypt.

    Kept chunks stay, as for a connection that refuses Otari: fixing the configuration makes resuming useful.
    """
    return IngestionRefusedError(
        "server_error",
        "The store's vector database is not configured, has changed since the store was created, or its key cannot "
        "be read, which an operator needs to fix.",
        resumable=True,
    )


# What resolving a store's database raises when the configuration, not the database, is at fault.
_CONFIGURATION_ERRORS = (NoVectorDatabaseError, VectorDatabaseUnavailableError, SecretBoxUnavailableTenancyError)


# What a file cut at each extraction ceiling is refused with, naming the one it reached.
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
    """What a file's chunks are cut from and with, and embedded by: a resume carries on only where it matches."""
    facts = [
        CHUNKER_VERSION,
        text_hash,
        target.max_tokens,
        target.overlap_tokens,
        target.model,
        target.index_version,
        sorted(target.attributes.items()),
    ]
    return hashlib.sha256(json.dumps(facts, default=str).encode()).hexdigest()


def _being_stopped() -> bool:
    """Whether a ``CancelledError`` just caught is this task's own stop, rather than that of something it awaited."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


async def _settled[T](step: Awaitable[T]) -> T:
    """Await ``step``; when the caller is stopped meanwhile, let it run up to ``_SETTLE_SECONDS`` more first.

    For a step whose interruption costs money or leaves the job behind: a write and its record, a job's
    ending. The stop is passed on once the step ends or that time is up, and a step still running then is
    stopped too, so nothing outlives the worker.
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
    """Await ``step`` on a task of its own; when the caller is stopped meanwhile, cancel it at once too.

    For a step that settles something as it unwinds, which it gets ``_SETTLE_SECONDS`` to do; one that takes
    longer is left as ``_stopped`` leaves one. It must use nothing its caller closes.
    """
    task = asyncio.ensure_future(step)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await _stopped(task, within=_SETTLE_SECONDS)
        raise


async def _stopped(task: "asyncio.Future[Any]", *, within: float | None = None) -> None:
    """Stop ``task`` and give it ``within`` seconds (``_UNWIND_SECONDS`` by default) to unwind before its caller
    goes on.

    One that takes longer is handed to the worker pool it runs in (``_STRAGGLERS``), which waits for it before
    shutdown goes on to close the engine and the database clients it may still be using.
    """
    task.cancel()
    if task.done():
        with suppress(Exception, asyncio.CancelledError):
            task.result()
        return
    # Handed over before the wait, which a stop of the caller can cut short.
    task.add_done_callback(lambda done: done.cancelled() or done.exception())
    stragglers = _STRAGGLERS.get()
    if stragglers is not None:
        stragglers.add(task)
        task.add_done_callback(stragglers.discard)
    await asyncio.wait({task}, timeout=_UNWIND_SECONDS if within is None else within)


# The steps a worker pool's loops stopped that were still unwinding, which the pool waits for before it returns.
_STRAGGLERS: contextvars.ContextVar["set[asyncio.Future[Any]] | None"] = contextvars.ContextVar(
    "vector_store_ingestion_stragglers", default=None
)


def _pin_lost(target: "_Target") -> IngestionRefusedError:
    # The file's message is read by whoever reads the store: it names the model as the store does, and only the log
    # names the deployment's provider instance.
    logger.warning("The embedding model %s a vector store is pinned to no longer resolves", target.model)
    return IngestionRefusedError(
        "server_error",
        f"The store's embedding model {target.model_name}, which its chunks were embedded with, no longer resolves on "
        "this deployment. Restore its configuration, or create a new store.",
    )


def _check_vectors(target: "_Target", pieces: Sequence[tuple["_Piece", list[float]]]) -> None:
    """Every vector of a batch is non-empty, finite and of one width, the store's when it has one."""
    widths = {len(vector) for _piece, vector in pieces}
    if not pieces or 0 in widths:
        raise IngestionRetryableError("The embedding model answered with an empty vector.")
    if len(widths) > 1:
        raise IngestionRetryableError("The embedding model answered with vectors of different widths.")
    if not all(math.isfinite(value) for _piece, vector in pieces for value in vector):
        raise IngestionRetryableError("The embedding model answered with a vector that is not finite.")
    _check_dimension(target, widths.pop())


def _limits_of(target: "_Target") -> ProviderMetadata:
    """What the store's kind of database takes: how wide a vector, and how many records in one request."""
    return AnyVector.get_provider_metadata(target.database.provider)


def _check_dimension(target: "_Target", dimension: int) -> None:
    widest = _limits_of(target).max_dimension
    if dimension > widest:
        raise IngestionRefusedError(
            "server_error",
            f"The embedding model returned vectors of {dimension} dimensions; the store's database holds at most "
            f"{widest}.",
        )
    if target.dimension is not None and target.dimension != dimension:
        raise IngestionRefusedError(
            "server_error",
            f"The embedding model returned vectors of {dimension} dimensions; the store holds {target.dimension}.",
        )


def _collection_mismatch() -> IngestionRefusedError:
    return IngestionRefusedError(
        "server_error", "The store's collection has another shape than the embedding model's vectors."
    )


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
        self._sweep_after: datetime | None = None

    @staticmethod
    def chunk_id(
        store_id: str, file_id: str, generation: uuid.UUID, index_version: int, ordinal: int, part: str = ""
    ) -> str:
        """The id a chunk is written under: the same for the same piece of the same job's file and index, always."""
        name = f"{store_id}/{file_id}/{generation}/{index_version}/{ordinal}"
        return str(uuid.uuid5(_CHUNK_NAMESPACE, f"{name}/{part}" if part else name))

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
                    if _being_stopped():
                        raise
                    # Something it awaited was cancelled, not this loop: ending here would end it for good, and
                    # silently, since a task group takes a cancelled task for one that was told to stop.
                    logger.warning("Vector store ingestion was interrupted; retrying in %ss", poll_interval)
                    ran = False
                except Exception:
                    # An escaping error would end this loop, and nothing restarts it.
                    logger.warning("Vector store ingestion failed; retrying in %ss", poll_interval, exc_info=True)
                    ran = False
                if _being_stopped():
                    # A step took the stop for a failure of its own, as a budget refund can: claim no other job.
                    raise asyncio.CancelledError
                if not ran:
                    await asyncio.sleep(poll_interval)

        # A task group, not gather: cancelled at shutdown, it returns only once every loop has unwound. Gather
        # returns when the first one has, leaving another mid-transaction while the app closes its engine. The
        # steps the loops stopped and left unwinding are waited for too; the app's shutdown bound limits both.
        stragglers: set[asyncio.Future[Any]] = set()
        token = _STRAGGLERS.set(stragglers)
        try:
            async with asyncio.TaskGroup() as group:
                for _ in range(concurrency):
                    group.create_task(loop())
        finally:
            _STRAGGLERS.reset(token)
            # Bounded here, so the count is said whether or not anything cancels this again: what they were doing
            # (a job's ending, a hand-back) is left as it stands, and each job waits for its lease to run out.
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
        """One transaction, committed when the block ends."""
        async with self._units() as uow, uow:
            yield VectorStoreRepositories.on(uow)

    async def run_once(self) -> bool:
        """Sweep due kept chunks, then claim one job and run it to an end. False when there was nothing to do."""
        now = self._clock()
        swept = more_due = False
        if self._sweep_after is None or now >= self._sweep_after:
            # A queue that is never empty would otherwise starve the sweep.
            self._sweep_after = now + _SWEEP_EVERY
            ends = asyncio.get_running_loop().time() + _SWEEP_SECONDS
            for _ in range(_SWEEP_BATCH):
                if not await self._sweep_kept():
                    break
                swept = True
                if asyncio.get_running_loop().time() >= ends:
                    more_due = True
                    break
            else:
                more_due = True
            # A sweep waits on the tenant's database, so a claim stamped with the time before it would start out
            # that much nearer its lease's end, or past it, for another worker to take over at once.
            now = self._clock()
        stale = now - self._limits.lease
        claim: _Claim | None = None
        async with self._tx() as repos:
            # Read first, in a transaction of its own: a claim takes SQLite's one write lock, which a worker with
            # nothing to do must not take at every poll.
            ready = await repos.jobs.any_ready(now=now, lease_expired_before=stale)
        if ready:
            async with self._tx() as repos:
                job = await repos.jobs.claim_next(
                    worker=self._worker,
                    now=now,
                    lease_expired_before=stale,
                    workspace_cap=self._limits.workspace_cap,
                )
                claim = None if job is None else self._claim_of(job)
        if claim is None:
            if more_due:
                # Nothing waits behind the sweep, so it goes on at once rather than a minute from now.
                self._sweep_after = None
            return swept
        logger.info(
            "Ingesting file %s into vector store %s (job %s, attempt %d)",
            claim.file_id,
            claim.store_id,
            claim.job_id,
            claim.attempt,
        )
        await self._run(claim)
        return True

    @staticmethod
    def _claim_of(job: VectorStoreJob) -> _Claim:
        assert job.file_id is not None  # an ingest_file job always names its file
        return _Claim(
            job.id,
            job.attempts,
            job.uncounted_attempts,
            job.vector_store_id,
            job.file_id,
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
                if claim.spent > self._limits.max_attempts:
                    # Taken over after a worker died on its last attempt: as attempts that ran out, its chunks stay.
                    await _settled(
                        self._fail(
                            claim, target, "server_error", "Ingestion did not finish after several attempts.", keep=True
                        )
                    )
                    return
                await self._ingest_in_time(claim, target)
            except _Lost:
                await _settled(self._on_lost(claim, target))
            except IngestionRefusedError as exc:
                await _settled(self._fail(claim, target, exc.code, exc.message, keep=exc.resumable))
            except IngestionRetryableError as exc:
                await _settled(self._retry_or_fail(claim, target, exc.message))
            except asyncio.CancelledError:
                if _being_stopped():
                    raise
                # Counted as a try, as any failure is: handed back as at shutdown, it could come round for ever.
                logger.warning("Ingestion of file %s was interrupted by a cancelled step", claim.file_id)
                await _settled(self._retry_or_fail(claim, target, "The file could not be ingested."))
            except Exception:
                logger.exception("Ingestion of file %s in vector store %s failed", claim.file_id, claim.store_id)
                await _settled(self._retry_or_fail(claim, target, "The file could not be ingested."))
        except asyncio.CancelledError:
            if not _being_stopped():
                # A step of the ending was cancelled, not this worker. Handed back uncounted, the job could come
                # round for ever; left to its lease, its takeover counts this try.
                logger.warning(
                    "Ending ingestion job %s was interrupted by a cancelled step; it waits for its lease to run out",
                    claim.job_id,
                )
                return
            # Shutdown, during the attempt or while ending it: hand the job back without spending its attempt, so
            # restarts cannot use them up. Fenced on this claim, so an ending that already committed stays.
            beat.cancel()
            await self._release(claim, target)
            raise
        finally:
            beat.cancel()
            # Waited on, not awaited: its cancellation and a stop of this task that lands meanwhile look the same
            # when caught, and a stop swallowed here would have the loop claim another job during shutdown.
            await asyncio.wait({beat})

    async def _heartbeat(self, claim: _Claim) -> None:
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

    async def _release(self, claim: _Claim, target: _Target | None) -> None:
        """Best effort: hand the job back. When that fails the job waits for its lease to run out, attempt counted."""
        in_flight = target is not None and target.in_flight

        async def release() -> bool:
            async with self._tx() as repos:
                return await repos.jobs.release(claim.job_id, claim.attempt, self._clock(), new_generation=in_flight)

        task = asyncio.ensure_future(release())
        try:
            async with asyncio.timeout(_RELEASE_SECONDS):
                released = await asyncio.shield(task)
        except (Exception, asyncio.CancelledError):
            await _stopped(task)
            logger.warning("Could not hand back ingestion job %s at shutdown", claim.job_id, exc_info=True)
            return
        if released:
            logger.info("Handed back ingestion job %s at shutdown", claim.job_id)

    @staticmethod
    async def _hold(
        repos: VectorStoreRepositories, claim: _Claim
    ) -> tuple[VectorStore | None, VectorStoreFile | None, VectorStoreJob | None]:
        """The store, the attachment and the job, locked in that order until the transaction ends.

        The domain's written lock order (``_service``, above ``WorkspaceChecks``), so a worker and a route wait
        for one another rather than deadlock. The job is None unless this claim still holds it, and so it is
        while the store or the attachment is being removed: nothing more is sent for either.
        """
        store = await repos.stores.by_id_held(claim.store_id)
        row = await repos.files.in_store_locked(claim.store_id, claim.file_id)
        job = await repos.jobs.held(claim.job_id, claim.attempt)
        if (store is not None and store.removing_at is not None) or (row is not None and row.removing_at is not None):
            job = None
        return store, row, job

    # The job's steps.

    async def _target(self, claim: _Claim) -> _Target | None:
        """Read the store, the file and the database the job writes to. None when there is nothing to do."""
        async with self._tx() as repos:
            store, row, job = await self._hold(repos, claim)
            if job is None or store is None or row is None:
                raise _Lost
            if row.status != VectorStoreFileStatus.IN_PROGRESS:
                # Cancelled, or finished by an earlier claim: nothing to ingest.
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
                requested_dimension=store.embedding_dimension if store.embedding_dimension_requested else None,
                pinned=store.embedding_target is not None,
            )

    async def _ingest_in_time(self, claim: _Claim, target: _Target) -> None:
        """Run the attempt, stopping it once it has run longer than the per-job limit."""
        deadline = asyncio.timeout(self._limits.job_timeout)
        try:
            async with deadline:
                await self._ingest(claim, target)
        except TimeoutError:
            if not deadline.expired():
                raise
            raise IngestionRetryableError(
                f"Ingesting this file took longer than {int(self._limits.job_timeout)} seconds."
            ) from None

    async def _ingest(self, claim: _Claim, target: _Target) -> None:
        # Held to the user who attached the file, from before it is read: text read as one user's is never embedded
        # or published as another's.
        acting = target.acting = await self._embedder.identify(claim.api_key_id, target.workspace_id, claim.user_id)
        await self._pin_model(target)
        filename, chunks, text_hash = await self._cut(claim, target, FileScope(acting.user_id, target.workspace_id))
        target.fingerprint = _fingerprint(text_hash, target)

        start = 0
        checkpoint = claim.checkpoint or {}
        if checkpoint.get("fingerprint") == target.fingerprint:
            start = claim.next_ordinal
            target.usage_bytes = int(checkpoint.get("usage_bytes", 0))
        elif checkpoint.get("next_ordinal"):
            await self._start_over(claim, target)
        # Checked with every batch already written too: a file is not published over a collection that is gone.
        await self._reach_database(claim, target)
        if start < len(chunks):
            await self._clear_past_checkpoint(claim, target, start)
        for offset in range(start, len(chunks), self._limits.batch):
            batch = chunks[offset : offset + self._limits.batch]
            pieces = await self._embed(claim, target, [_Piece.whole(chunk) for chunk in batch])
            # Off the event loop: a large batch holds millions of values.
            await asyncio.to_thread(_check_vectors, target, pieces)
            if not target.pinned:
                pieces = await self._pin(claim, target, text_hash, batch, pieces)
            await self._ensure_collection(claim, target, len(pieces[0][1]))
            await self._write(claim, target, pieces, filename)
        # Checked again before publishing: the key may have been revoked, or lost a scope or its owner, since the last
        # embedding call, or before an attempt whose batches were all written already and so makes none.
        await self._embedder.confirm(acting)
        await self._complete(claim, target, chunks)

    async def _cut(self, claim: _Claim, target: _Target, scope: FileScope) -> tuple[str | None, list[Chunk], str]:
        """Read the file and cut its text: its name, its chunks and the text's hash.

        The text itself goes when this returns, rather than being held while every chunk is embedded.
        """
        filename, data, mime_type = await self._read(claim.file_id, scope)
        extracted = await self._extract(claim, data, mime_type, filename)
        del data
        if extracted.detail == "truncated":
            # Indexing the start alone would show the file completed with its end missing from every search.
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
        return filename, chunks, text_hash

    async def _pin_model(self, target: _Target) -> None:
        """Choose the model to embed with: the one the store is pinned to, never whatever its name reaches today.

        A pinned store checks its pin still reaches itself, so an alias, routing policy or catalog entry changed
        since cannot put a second model's vectors in it. A store not pinned yet holds no chunks: its name is
        resolved here and the model it reaches is only a candidate, pinned by ``_pin`` once it has embedded.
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
        batch: Sequence[Chunk],
        pieces: list[tuple[_Piece, list[float]]],
    ) -> list[tuple[_Piece, list[float]]]:
        """Pin the candidate model once it has embedded a batch the store can hold, before anything is written.

        A model that cannot embed (a chat model an alias named, say) never gets here, so a later file, once the
        name is fixed, resolves it afresh. The pin is conditional: when another file pinned another model first,
        this batch is embedded again with that one, and this file carries on with it.
        """
        async with self._tx() as repos:
            # Under this claim, as a write is: an attempt taken over, or a file being removed, pins nothing.
            _store, _row, job = await self._hold(repos, claim)
            if job is None:
                raise _Lost
            await repos.stores.pin_embedding_target(claim.store_id, target.model)
            store = await repos.stores.by_id(claim.store_id)
        if store is None or store.embedding_target is None:
            raise _Lost
        target.pinned = True
        if store.embedding_target == target.model:
            return pieces
        logger.info("Vector store %s was pinned to another embedding model first; embedding with it", claim.store_id)
        target.model = store.embedding_target
        await self._pin_model(target)
        target.fingerprint = _fingerprint(text_hash, target)
        again = await self._embed(claim, target, [_Piece.whole(chunk) for chunk in batch])
        await asyncio.to_thread(_check_vectors, target, again)
        return again

    async def _start_over(self, claim: _Claim, target: _Target) -> None:
        """Start from the first chunk under a new generation, the earlier one's chunks cut or embedded otherwise.

        A deploy that changed the chunker, other chunking settings, attributes or model since the failure
        would otherwise put chunks of two cuts side by side. Nothing is deleted first: the earlier
        generation's chunks are deleted when this one completes, or fails without keeping its own chunks, and by
        the retention sweep otherwise. Search will never count them.
        """
        target.generation = await self._drop_checkpoint(claim)
        logger.info("Ingestion of file %s starts over: its earlier chunks were cut otherwise", claim.file_id)

    async def _drop_checkpoint(self, claim: _Claim) -> uuid.UUID:
        """Give the job a new generation and no checkpoint, so nothing resumes over the chunks of its current one."""
        generation = uuid.uuid4()
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is None:
                raise _Lost
            await self._settle(repos, claim, {"checkpoint": None, "generation": generation})
        return generation

    async def _clear_past_checkpoint(self, claim: _Claim, target: _Target, start: int) -> None:
        """Delete what this generation wrote at ``start`` or after, which no checkpoint covers, before writing there.

        Each such write was confirmed: one that was not hands its job on under a new generation. So once deleted
        it cannot land again, and the generation holds only checkpointed batches, each cut and embedded once. A
        chunk written in parts and then whole, or cut otherwise after a deploy, is never published twice.
        """
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is None:
                raise _Lost
            ids = list(await repos.chunks.ids_from_ordinal(claim.store_id, claim.file_id, target.generation, start))
        if not ids:
            return
        if target.collection_created:
            # Until it is confirmed, the delete could land after this generation writes those ids again.
            target.sending = True
            try:
                async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                    await client.delete(target.collection, ids)
            except NotFoundError:
                # The collection went under a store that is still here: its ids stay recorded for removing the
                # file later, and nothing more is embedded for a collection that is not there.
                target.sending = False
                await self._still_current(claim)
                raise IngestionRefusedError(
                    "server_error", "The store's collection is missing from its vector database."
                ) from None
            except _NOTHING_IN_FLIGHT as exc:
                target.sending = False
                raise self._database_failure(exc) from None
            except (AnyVectorError, TimeoutError) as exc:
                raise self._database_failure(exc) from None
            target.sending = False
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is None:
                raise _Lost
            await repos.chunks.forget(claim.store_id, claim.file_id, ids)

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
        """Check the database answers, and holds the store's collection where it should, before paying to embed.

        A collection created before chunks carried a generation gets its index here, before any such chunk is
        written: a database may refuse to filter on a key it does not index, so to delete those chunks.
        """
        await self._still_current(claim)
        try:
            async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                if not target.collection_created:
                    await client.probe()
                    return
                try:
                    await client.ensure_indexes(target.collection, [_FILE_ID_KEY, GENERATION_KEY])
                except NotFoundError:
                    # Only the collection lookup may say so: a not-found elsewhere is about the server.
                    raise IngestionRefusedError(
                        "server_error", "The store's collection is missing from its vector database."
                    ) from None
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            raise self._database_failure(exc) from None

    async def _extract(
        self, claim: _Claim, data: bytes, mime_type: str, filename: str | None
    ) -> file_extractors.ExtractionResult:
        """Extract the file's text on the extraction pool, after any earlier attempt's extraction of it ends.

        An attempt stopped by its time limit leaves its thread running, which nothing can stop; a retry in this
        process waits for that thread, within its own time limit, instead of running beside it.
        """
        key = (claim.store_id, claim.file_id)
        # Looked up again after each wait: another attempt waiting on the same one may have started its own.
        while (earlier := _EXTRACTING.get(key)) is not None and not earlier.done():
            # Waited on, not awaited: when the attempt it belongs to gives it up, its cancellation is not this
            # one's, and when this one is stopped, the extraction is not its to cancel.
            over = asyncio.wrap_future(earlier)
            over.add_done_callback(lambda done: done.cancelled() or done.exception())
            await asyncio.wait({over})
        return await asyncio.wrap_future(_start_extraction(self._limits.concurrency, key, data, mime_type, filename))

    async def _embed(self, claim: _Claim, target: _Target, pieces: list[_Piece]) -> list[tuple[_Piece, list[float]]]:
        """Embed ``pieces``; where the model refuses one as too long, embed it in halves instead.

        The claim is checked around every call's admission, each half's included. Before it, so a lost claim counts
        against no rate limit and reserves nothing; and as the call is sent, since admission can wait: each call is
        billed, and what a lost claim embeds is never published.
        """
        assert target.acting is not None
        await self._still_current(claim)
        try:
            # On a task of its own, which owns the call's session: stopped, the call settles what it held before it
            # ends, and one held up at that is left to finish there rather than holding up the hand-back.
            vectors = await _detachable(
                self._embedder.embed(
                    target.acting,
                    target.model,
                    [piece.text for piece in pieces],
                    claim.client_country,
                    target.requested_dimension,
                    before_sending=partial(self._still_current, claim),
                )
            )
        except EmbeddingTargetMovedError:
            # Checked at every call, not once per attempt: the name is resolved again for each one it sends.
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
                raise IngestionRefusedError(
                    "invalid_file", "Part of the file is longer than the embedding model takes, even cut small."
                ) from None
            return [*await self._embed(claim, target, [halves[0]]), *await self._embed(claim, target, [halves[1]])]
        if len(vectors) != len(pieces):
            raise IngestionRetryableError("The embedding model answered with the wrong number of vectors.")
        return list(zip(pieces, vectors, strict=True))

    async def _still_current(self, claim: _Claim) -> None:
        """Before each embedding call and each vector database call that writes: the claim still holds the job, and
        its store and the file's attachment still exist and are not being removed.

        Read under their locks, which are released before the call goes out. So a removal stops every later call, but
        the one just checked can still be sent, and land, after the removal's delete: the removal leaves a record of
        what to delete again (``vector_store_leftovers``), and search will never return a chunk of a generation not
        published. It runs on Otari's own database, so outside the vector database's deadline and error handling.
        """
        async with self._tx() as repos:
            store, row, job = await self._hold(repos, claim)
            if job is None or store is None or row is None:
                raise _Lost

    async def _ensure_collection(self, claim: _Claim, target: _Target, dimension: int) -> None:
        """Check the vectors fit the store, creating its collection from the first ones when it has none.

        Creating a collection is idempotent in any-vector, so two files that both
        find none create the one collection the store's name gives; recording it
        is conditional, so one records it and the other only reads it back. Never
        for a store that is gone.
        """
        _check_dimension(target, dimension)
        if target.collection_created:
            return

        await self._still_current(claim)
        try:
            async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                await client.create_collection(
                    target.collection, dimension=dimension, indexed_keys=[_FILE_ID_KEY, GENERATION_KEY]
                )
        except _PERMANENT_DATABASE_ERRORS:
            raise _collection_mismatch() from None
        except (AnyVectorError, ValueError, TimeoutError) as exc:
            raise self._database_failure(exc) from None
        # Before it is recorded, so a store deleted meanwhile has this collection dropped (``_on_lost``).
        target.collection_created = True
        target.created_here = True
        async with self._tx() as repos:
            # Recorded for the store whatever became of this file: one removed meanwhile still leaves the
            # collection in a store that goes on. Never for a store that is gone or being deleted.
            store, _row, job = await self._hold(repos, claim)
            recorded = False
            if store is not None and store.removing_at is None:
                recorded = await repos.stores.record_collection(claim.store_id, dimension)
                store = await repos.stores.by_id(claim.store_id)
        if job is None or store is None:
            raise _Lost
        if store.embedding_dimension != dimension:
            raise _collection_mismatch()
        if recorded:
            logger.info("Created the collection of vector store %s with dimension %d", claim.store_id, dimension)
        target.dimension = dimension

    async def _write(
        self, claim: _Claim, target: _Target, pieces: Sequence[tuple[_Piece, list[float]]], filename: str | None
    ) -> None:
        ids = [
            self.chunk_id(
                claim.store_id, claim.file_id, target.generation, target.index_version, piece.chunk.ordinal, piece.part
            )
            for piece, _vector in pieces
        ]
        points = [
            Point(
                id=point_id,
                vector=vector,
                text=piece.text,
                metadata={
                    **target.attributes,
                    _FILE_ID_KEY: claim.file_id,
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
        # The write and its records run to their end even when the time limit or shutdown stops the attempt
        # meanwhile, so a batch that landed is not embedded and paid for again.
        await _settled(self._write_and_record(claim, target, pieces, ids, points))

    async def _write_and_record(
        self,
        claim: _Claim,
        target: _Target,
        pieces: Sequence[tuple[_Piece, list[float]]],
        ids: list[str],
        points: list[Point],
    ) -> None:
        # Recorded first, under this claim's fence, so a cleanup by id finds every chunk that can reach the database,
        # one whose write lands after this attempt was taken over included.
        async with self._tx() as repos:
            store, row, job = await self._hold(repos, claim)
            if job is None or store is None or row is None:
                raise _Lost
            await repos.chunks.record(
                claim.store_id,
                claim.file_id,
                target.index_version,
                target.generation,
                [(point_id, piece.chunk.ordinal) for point_id, (piece, _vector) in zip(ids, pieces, strict=True)],
            )
        target.written.extend(ids)
        # Never more than any-vector sends at once: it would split the portion with no check in between.
        step = min(_limits_of(target).upsert_batch, max(1, _WRITE_VALUES // len(points[0].vector)))
        for start in range(0, len(points), step):
            await self._upsert(claim, target, points[start : start + step])
        chunks = {piece.chunk.ordinal: piece.chunk for piece, _vector in pieces}
        usage_bytes = target.usage_bytes + sum(len(chunk.text.encode()) for chunk in chunks.values())
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is None:
                raise _Lost
            await self._settle(
                repos,
                claim,
                {
                    "checkpoint": {
                        "index_version": target.index_version,
                        "next_ordinal": pieces[-1][0].chunk.ordinal + 1,
                        "fingerprint": target.fingerprint,
                        "usage_bytes": usage_bytes,
                    },
                    "heartbeat_at": self._clock(),
                },
            )
        target.usage_bytes = usage_bytes

    async def _upsert(self, claim: _Claim, target: _Target, points: list[Point]) -> None:
        """Write ``points``, one request's worth, trying again in process on a failure that may pass, since their
        vectors are paid for.

        Ids are fixed, so a write that partly landed is overwritten by the next try. A try that failed with no
        refusal (a timeout, an unconfirmed answer, a broken connection) may still land later, after a try that
        is confirmed included, so it leaves the attempt unsure for good (``_Target.unsure``). Each try is
        checked first (``_still_current``), so a removal stops all but the one already on its way.
        """
        for attempt in range(len(_WRITE_RETRY_WAITS) + 1):
            await self._still_current(claim)
            target.sending = True
            try:
                async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                    await client.upsert(target.collection, points)
                target.sending = False
                return
            except _NOTHING_IN_FLIGHT as exc:
                # A portion written before this one is on record past the checkpoint, so the next attempt deletes it
                # first.
                target.sending = False
                raise self._database_failure(exc) from None
            except NotFoundError:
                target.sending = False
                await self._still_current(claim)
                raise IngestionRefusedError(
                    "server_error", "The store's collection is missing from its vector database."
                ) from None
            except (AnyVectorError, TimeoutError) as exc:
                target.unsure = True
                if attempt == len(_WRITE_RETRY_WAITS):
                    raise self._database_failure(exc) from None
                logger.warning("Vector database write failed during ingestion, trying again: %s", failure_tag(exc))
                await asyncio.sleep(_WRITE_RETRY_WAITS[attempt])

    async def _complete(self, claim: _Claim, target: _Target, chunks: Sequence[Chunk]) -> None:
        async with self._tx() as repos:
            _store, row, job = await self._hold(repos, claim)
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
                    "published_generation": target.generation,
                },
            )
            await self._settle(
                repos,
                claim,
                {"status": VectorStoreJobStatus.SUCCEEDED, "last_error": None, "updated_at": self._clock()},
            )
            recorded = await repos.chunks.generations_for_file(claim.store_id, claim.file_id)
            superseded = [g for g in recorded if g != target.generation]
            superseded_ids = await repos.chunks.ids_for_generations(claim.store_id, claim.file_id, superseded)
        INGESTED_FILES.labels(outcome="completed").inc()
        if superseded:
            # Tried once, and their ids stay recorded: the file's removal deletes what this could not, and what an
            # attempt taken over may still write.
            await self._delete_chunks(claim, target, superseded, superseded_ids)
        logger.info("Ingested file %s into vector store %s: %d chunks", claim.file_id, claim.store_id, len(chunks))

    # Endings other than success.

    def _database_failure(self, exc: AnyVectorError | ValueError | TimeoutError) -> Exception:
        if isinstance(exc, _PERMANENT_DATABASE_ERRORS):
            return _collection_mismatch()
        if isinstance(exc, _CONNECTION_ERRORS):
            # Nothing a retry changes, though fixing the connection does: what was embedded is kept for that.
            logger.warning("Vector database refused ingestion's connection: %s", failure_tag(exc))
            return IngestionRefusedError(
                "server_error",
                f"The store's vector database connection needs fixing ({failure_reason(exc)}).",
                resumable=True,
            )
        if isinstance(exc, ValueError):
            return IngestionRefusedError("server_error", "The vector database refused the chunks.")
        logger.warning("Vector database call failed during ingestion: %s", failure_tag(exc))
        return IngestionRetryableError(f"The vector database could not be written to ({failure_reason(exc)}).")

    async def _retry_or_fail(self, claim: _Claim, target: _Target | None, message: str) -> None:
        if claim.spent >= self._limits.max_attempts:
            await self._fail(claim, target, "server_error", message, keep=True)
            return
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
                        "run_after": self._clock() + _backoff(claim.spent),
                        "claimed_by": None,
                        "heartbeat_at": None,
                        "last_error": message[:1024],
                        "updated_at": self._clock(),
                        **_handed_over(target),
                    },
                )
        except _Lost:
            await self._on_lost(claim, target)
            return
        INGESTED_FILES.labels(outcome="retried").inc()
        logger.info("Ingestion of file %s will be retried (attempt %d failed)", claim.file_id, claim.attempt)

    async def _fail(
        self, claim: _Claim, target: _Target | None, code: str, message: str, *, keep: bool = False
    ) -> None:
        """Fail the file with OpenAI's error code.

        With ``keep`` (a failure that may pass, or one fixing the connection
        mends), the batches already recorded stay in the database and the
        checkpoint stays on the job, marked resumable, until the retention
        sweep deletes them, so attaching the file again meanwhile carries on
        after them; the file reports them as its chunks and bytes until then.
        Otherwise every chunk this job's generations recorded is deleted, once
        the checkpoint is gone and the job has a new generation: shutdown may
        hand the job back part way through the delete, and the next attempt must
        neither skip batches that are deleted nor write where it may land. Where
        that cannot be done (the database unreachable, or the cleanup past its
        time limit) the chunk ids stay recorded, so a removal of the file later
        still finds them. A failure that keeps its chunks sets their deadline
        whenever any are recorded, a batch past the checkpoint included.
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
            _store, row, job = await self._hold(repos, claim)
            if job is None or row is None:
                lost = True
            else:
                lost = False
                if removed:
                    await repos.chunks.forget_generations(claim.store_id, claim.file_id, _settled_generations(target))
                handed_over = _handed_over(target)
                handed_over.pop("checkpoint", None)
                checkpoint: dict[str, Any] | None = None
                kept_chunks = kept_bytes = 0
                holds_chunks = bool(await repos.chunks.generations_for_file(claim.store_id, claim.file_id))
                if keep:
                    # A new generation starts from the first chunk: the old one's checkpoint means nothing to it.
                    checkpoint = {**({} if handed_over else job.checkpoint or {}), "resumable": True}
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
                        **handed_over,
                    },
                )
        if lost:
            await self._on_lost(claim, target)
            return
        INGESTED_FILES.labels(outcome="failed").inc()
        logger.info("Ingestion of file %s in vector store %s failed: %s", claim.file_id, claim.store_id, code)

    async def _sweep_kept(self) -> bool:
        """Delete the kept chunks of one failed file nobody resumed in time. False when none is due.

        The job stops being resumable in the same step that picks it, and a resume
        checks that under the job's lock, so the two cannot both proceed. The file
        says so from that step on, whatever becomes of the delete. A delete that
        fails is tried again a day later. The chunk ids stay recorded even once
        it succeeds, as a superseded generation's do: a worker suspended before its
        write may still send it, and the file's removal then deletes it and lists
        its generation.
        """
        now = self._clock()
        async with self._tx() as repos:
            # In a transaction of its own: on SQLite a lock taken after a read in the same one can be refused.
            due = await repos.jobs.next_kept_due(now)
        if due is None:
            return False
        job_id, store_id, file_id = due
        assert file_id is not None  # only a file's job keeps chunks
        async with self._tx() as repos:
            # The file, then the job, as a resume takes them: the other way round the two can deadlock.
            row = await repos.files.in_store_locked(store_id, file_id)
            job = await repos.jobs.locked(job_id)
            if (
                job is None
                or job.status != VectorStoreJobStatus.FAILED
                or job.kept_until is None
                or job.kept_until > now
            ):
                # Resumed, removed or swept by another worker since it was read. Another may be due.
                return True
            # With the checkpoint it had, so a cleanup by id reaches the batch an attempt left unrecorded past it.
            claim = self._claim_of(job)
            store = await repos.stores.by_id(claim.store_id)
            if store is None or row is None:
                await repos.jobs.change(job, {"kept_until": None, "checkpoint": None})
                return True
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
            # Read with the job, while the attachment is still the one that failed: one made again after this
            # transaction records generations of its own, which this sweep must never delete.
            generations = {claim.generation, *await repos.chunks.generations_for_file(claim.store_id, claim.file_id)}
            ids = list(await repos.chunks.ids_for_generations(claim.store_id, claim.file_id, generations))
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
        if target is None or not await self._delete_chunks(claim, target, generations, ids):
            logger.warning("Could not delete the kept chunks of file %s; trying again later", claim.file_id)
            return True
        async with self._tx() as repos:
            # Only while it is still this failed job's: a file removed and attached again is another job, and a
            # job resumed before this sweep picked it is no longer failed.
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
        """The database the store's chunks live in. Raises the refusal ``_unconfigured`` gives when unresolvable.

        A store on the deployment's database is written only while the database
        configured now is the one the store was created on, by the identity the
        routes check, so a change of database never sends its chunks elsewhere.
        """
        try:
            if store.connection_id is None:
                database = operator_database(self._config)
                if store.operator_database not in (database.operator_identity, database.operator_address_identity):
                    raise VectorDatabaseUnavailableError("the deployment's vector database has changed")
                return database
            return await self._connection_of(repos, store)
        except _CONFIGURATION_ERRORS:
            raise _unconfigured() from None

    async def _settle(self, repos: VectorStoreRepositories, claim: _Claim, values: dict[str, Any]) -> None:
        """Stage ``values`` on the job, fenced on this claim. Raises ``_Lost`` when the claim no longer holds it."""
        if not await repos.jobs.settle(claim.job_id, claim.attempt, values):
            raise _Lost

    async def _connection_of(self, repos: VectorStoreRepositories, store: VectorStore) -> ResolvedDatabase:
        assert store.connection_id is not None
        connection = await repos.connections.in_workspace(store.connection_id, store.workspace_id)
        if connection is None:
            raise NoVectorDatabaseError
        return tenant_database(connection, use_recorded_capabilities=True)

    async def _on_lost(self, claim: _Claim, target: _Target | None) -> None:
        """Stop, and remove what this job may have written after a delete cleaned up behind it.

        A job claimed again by another worker is that worker's to finish. A job
        that is gone went with its file or its store. A file's: this job's own
        chunks are deleted, never another attachment's. A deleted store's: a
        collection this attempt created, so after the delete dropped it or found
        none, is dropped. A forgotten store's is left untouched, as forgetting
        promises: it may hold another worker's finished files, which creating a
        collection that is already there does not tell apart.
        """
        async with self._tx() as repos:
            if await repos.jobs.get(claim.job_id) is not None:
                # Taken over, or its file or store is being removed: that removal deletes every chunk.
                logger.info("Ingestion job %s was taken over, or its file is being removed", claim.job_id)
                return
            store_gone = await repos.stores.by_id(claim.store_id) is None
            store_deleted = store_gone and await repos.leftovers.store_was_deleted(claim.store_id)
        INGESTED_FILES.labels(outcome="cancelled").inc()
        if target is None or not target.collection_created or (store_gone and not store_deleted):
            return
        if store_deleted and target.created_here:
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
            # Ids are recorded before any chunk is sent, so without one this attempt left nothing to delete.
            await self._delete_chunks(claim, target, [target.generation], target.written)
        logger.info("Ingestion of file %s in vector store %s stopped: it was removed", claim.file_id, claim.store_id)

    async def _delete_file_chunks(self, claim: _Claim, target: _Target) -> bool:
        """Delete every chunk the file's recorded generations wrote, this attempt's included. True when none is left.

        The generations are read only while this claim still holds the job, under its lock, so they are this
        attachment's alone: one made again after the delete is read records new generations, never among them.
        A claim taken over meanwhile deletes its own generation alone, so the successor's, which did not exist
        before the takeover, is never among them either.
        """
        async with self._tx() as repos:
            _store, _row, job = await self._hold(repos, claim)
            if job is not None:
                generations = {
                    target.generation,
                    *await repos.chunks.generations_for_file(claim.store_id, claim.file_id),
                }
            else:
                generations = {target.generation}
            ids = [
                *target.written,
                *await repos.chunks.ids_for_generations(claim.store_id, claim.file_id, generations),
            ]
        return await self._delete_chunks(claim, target, generations, ids)

    async def _delete_chunks(
        self, claim: _Claim, target: _Target, generations: Iterable[uuid.UUID], ids: Sequence[str]
    ) -> bool:
        """Delete the file's chunks of ``generations``, and none other. True when none of them can be left there.

        By filter on the file and those generations where the database can, and by
        ``ids`` (every id those generations recorded, which is every one they
        wrote) otherwise. A generation is never another attachment's or a later
        attempt's, so a delete that lands late removes nothing that stands.
        """
        if not target.collection_created:
            return True
        markers = sorted(str(generation) for generation in generations)
        unique = list(dict.fromkeys(ids))
        missing = False
        try:
            async with opened(self._databases, target.database, deadline=OPERATION_SECONDS) as client:
                by_filter = Capability.DELETE_BY_FILTER in await client.capabilities()
                try:
                    if by_filter and markers:
                        await client.ensure_indexes(target.collection, [_FILE_ID_KEY, GENERATION_KEY])
                        await client.delete_where(
                            target.collection, and_(eq(_FILE_ID_KEY, claim.file_id), in_(GENERATION_KEY, markers))
                        )
                    elif not by_filter and unique:
                        await client.delete(target.collection, unique)
                except NotFoundError:
                    # Only these may say the collection is missing, as the routes' file removal reads it.
                    missing = True
        except TimeoutError:
            logger.warning(
                "Deleting the chunks of file %s from vector store %s ran past its deadline; they stay recorded",
                claim.file_id,
                claim.store_id,
            )
            return False
        except (AnyVectorError, ValueError) as exc:
            logger.warning(
                "Could not delete the chunks of file %s from vector store %s: %s",
                claim.file_id,
                claim.store_id,
                failure_tag(exc),
            )
            return False
        if missing:
            # Deleted only if the store is gone too; a collection missing under a store that remains is not proof.
            async with self._tx() as repos:
                return await repos.stores.by_id(claim.store_id) is None
        return True


def _handed_over(target: _Target | None) -> dict[str, Any]:
    """What an ending attempt sets on its job so the next one cannot meet a write of its still in flight."""
    if target is not None and target.in_flight:
        return {"generation": uuid.uuid4(), "checkpoint": None}
    return {}


def _settled_generations(target: _Target | None) -> list[uuid.UUID]:
    """The generations whose recorded ids may go once their chunks are deleted: none still has a write in flight."""
    if target is None or target.in_flight:
        return []
    return [target.generation]
