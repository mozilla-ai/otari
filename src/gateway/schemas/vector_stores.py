"""Request and response models of the vector-stores domain.

The store and file shapes are OpenAI's, so a stock OpenAI client reads them,
with four additions on a store: ``embedding_model`` and ``embedding_dimension``,
which say what the store is pinned to, ``visibility``, which says who in its
workspace reaches it, and ``reindex``, its last re-index. The re-index,
connection and management shapes are Otari's own, and never carry the database's
key.
"""

import re
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from any_vector.postgres import MAX_CA_CERTIFICATE_CHARS
from gateway.core.metered_pricing import quantize_cost
from gateway.models.vector_stores import (
    ForgottenVectorStore,
    RemovalGivenUp,
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreFile,
    VectorStoreReindex,
    VectorStoreVisibility,
)

# OpenAI's bounds on a store's metadata and a file's attributes.
_MAX_PAIRS = 16
_MAX_KEY_LENGTH = 64
_MAX_VALUE_LENGTH = MAX_ATTRIBUTE_VALUE_CHARS = 512

# The chunking a file gets when its request asks for ``auto`` or names none: about 400 tokens, 15% overlap.
DEFAULT_MAX_CHUNK_SIZE_TOKENS = 400
DEFAULT_CHUNK_OVERLAP_TOKENS = 60


_HALF_SURROGATE = re.compile("[\ud800-\udfff]")


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def epoch_seconds(value: datetime) -> int:
    """A stored datetime as the UTC epoch seconds OpenAI's shapes carry."""
    return int(_as_utc(value).timestamp())


def _check_pairs(values: dict[str, Any] | None, *, label: str) -> dict[str, Any] | None:
    if values is None:
        return None
    if len(values) > _MAX_PAIRS:
        msg = f"{label} takes at most {_MAX_PAIRS} keys"
        raise ValueError(msg)
    for key, value in values.items():
        if len(key) > _MAX_KEY_LENGTH:
            msg = f"{label} keys are at most {_MAX_KEY_LENGTH} characters"
            raise ValueError(msg)
        if isinstance(value, str) and len(value) > _MAX_VALUE_LENGTH:
            msg = f"{label} values are at most {_MAX_VALUE_LENGTH} characters"
            raise ValueError(msg)
    return values


def _storable[T](value: T) -> T:
    # PostgreSQL refuses a NUL in text and in JSON, so it would fail as a 500 rather than a 422. It stores half a
    # surrogate pair in JSON and then fails every read inside that JSON. The messages are fixed and never quote the
    # value, which may be a key.
    if isinstance(value, str):
        if "\x00" in value:
            msg = "must not contain a NUL character"
            raise ValueError(msg)
        if _HALF_SURROGATE.search(value):
            msg = "must not contain half of a surrogate pair"
            raise ValueError(msg)
    return value


# Every string a request of this domain stores or looks up: a name, a key, a model, an address, an id, and the
# keys and values of metadata and attributes.
Text = Annotated[str, AfterValidator(_storable)]
_StrictText = Annotated[StrictStr, AfterValidator(_storable)]

Metadata = dict[Text, Annotated[Text, Field(max_length=_MAX_VALUE_LENGTH)]]

# An empty key is no key: sent as "", it is neither encrypted nor counted for the https rule.
DatabaseKey = Annotated[Text | None, BeforeValidator(lambda value: None if value == "" else value)]
# Finite only: NaN and the infinities are not JSON, so a row holding one could not be read back as JSON.
Attributes = dict[Text, _StrictText | StrictInt | Annotated[StrictFloat, Field(allow_inf_nan=False)] | StrictBool]


def _encodable[T](value: T) -> T | str:
    return _HALF_SURROGATE.sub("\ufffd", value) if isinstance(value, str) else value


# Text an answer carries from a row or a database that may predate ``_storable``: half a surrogate pair has no UTF-8
# form, so encoding it would fail the whole answer.
ShownText = Annotated[str, BeforeValidator(_encodable)]
ShownAttributes = dict[
    ShownText, Annotated[StrictStr, BeforeValidator(_encodable)] | StrictInt | StrictFloat | StrictBool
]


class ExpiresAfter(BaseModel):
    """When an unused store expires: ``days`` after it was last active."""

    anchor: Literal["last_active_at"] = "last_active_at"
    days: int = Field(ge=1, le=365)


class StaticChunking(BaseModel):
    max_chunk_size_tokens: int = Field(ge=100, le=4096)
    chunk_overlap_tokens: int = Field(ge=0)

    @model_validator(mode="after")
    def _overlap_at_most_half(self) -> Self:
        if self.chunk_overlap_tokens > self.max_chunk_size_tokens // 2:
            msg = "chunk_overlap_tokens must not exceed half of max_chunk_size_tokens"
            raise ValueError(msg)
        return self


class AutoChunkingStrategy(BaseModel):
    type: Literal["auto"] = "auto"


class StaticChunkingStrategy(BaseModel):
    type: Literal["static"] = "static"
    static: StaticChunking


ChunkingStrategyRequest = Annotated[AutoChunkingStrategy | StaticChunkingStrategy, Field(discriminator="type")]


def resolved_chunking(strategy: AutoChunkingStrategy | StaticChunkingStrategy | None) -> dict[str, Any]:
    """The static chunking a file is recorded with: as asked, or Otari's default for ``auto`` and none."""
    if isinstance(strategy, StaticChunkingStrategy):
        return strategy.model_dump()
    return StaticChunkingStrategy(
        static=StaticChunking(
            max_chunk_size_tokens=DEFAULT_MAX_CHUNK_SIZE_TOKENS,
            chunk_overlap_tokens=DEFAULT_CHUNK_OVERLAP_TOKENS,
        )
    ).model_dump()


Visibility = Literal["private", "workspace"]

_VISIBILITY_DESCRIPTION = (
    "Who in the workspace reaches the store: private, only keys of the user who created it; workspace, every key "
    "of the workspace that holds the vector store scopes. Only the store's creator may change it."
)


class VectorStoreCreateRequest(BaseModel):
    """OpenAI's create request, plus the embedding model the store is pinned to."""

    name: Text | None = Field(default=None, max_length=512)
    file_ids: list[Text] | None = Field(default=None, max_length=100)
    expires_after: ExpiresAfter | None = None
    chunking_strategy: ChunkingStrategyRequest | None = None
    metadata: Metadata | None = None
    embedding_model: Text | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description=(
            "The embedding model the store is pinned to, as provider:model. Defaults to the workspace's "
            "connection's default, then the deployment's. A re-index changes it later."
        ),
    )
    embedding_dimension: int | None = Field(
        default=None,
        ge=1,
        le=65536,
        description=(
            "The dimension of the model's vectors. When it is known the store's collection is created at once; "
            "otherwise the first ingested file sets it."
        ),
    )
    visibility: Visibility = Field(default="private", description=f"{_VISIBILITY_DESCRIPTION} Defaults to private.")

    @model_validator(mode="after")
    def _bounded_metadata(self) -> Self:
        _check_pairs(self.metadata, label="metadata")
        return self


class VectorStoreUpdateRequest(BaseModel):
    """OpenAI's modify request, plus ``visibility``. ``embedding_model`` and ``embedding_dimension`` are refused."""

    name: Text | None = Field(default=None, max_length=512)
    expires_after: ExpiresAfter | None = None
    metadata: Metadata | None = None
    visibility: Visibility | None = Field(default=None, description=_VISIBILITY_DESCRIPTION)
    embedding_model: str | None = None
    embedding_dimension: int | None = None

    @model_validator(mode="after")
    def _bounded_metadata(self) -> Self:
        _check_pairs(self.metadata, label="metadata")
        return self


class FileCounts(BaseModel):
    in_progress: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    total: int = 0


ReindexStatus = Literal["queued", "in_progress", "paused", "completed", "failed", "cancelled"]


class LastReindex(BaseModel):
    """A store's last re-index, whatever became of it. ``GET .../reindexes/{id}`` says more."""

    id: str
    status: ReindexStatus


class VectorStoreObject(BaseModel):
    """One store in OpenAI's vector store shape."""

    id: str
    object: Literal["vector_store"] = "vector_store"
    created_at: int
    name: str | None
    usage_bytes: int
    file_counts: FileCounts
    status: Literal["expired", "in_progress", "completed"]
    expires_after: ExpiresAfter | None
    expires_at: int | None
    last_active_at: int | None
    metadata: dict[ShownText, ShownText]
    embedding_model: str
    embedding_dimension: int | None
    visibility: Visibility
    reindex: LastReindex | None

    @classmethod
    def of(
        cls,
        row: VectorStore,
        *,
        counts: FileCounts,
        usage_bytes: int,
        now: datetime,
        last_reindex: tuple[str, str] | None,
    ) -> Self:
        """Build the shape from a store's row, the tally of its files, and the id and status of its last re-index."""
        expired = row.expires_at is not None and _as_utc(row.expires_at) <= now
        status: Literal["expired", "in_progress", "completed"]
        if expired:
            status = "expired"
        elif counts.in_progress:
            status = "in_progress"
        else:
            status = "completed"
        return cls(
            id=row.id,
            created_at=epoch_seconds(row.created_at),
            name=row.name,
            usage_bytes=usage_bytes,
            file_counts=counts,
            status=status,
            expires_after=None if row.expires_after is None else ExpiresAfter.model_validate(row.expires_after),
            expires_at=None if row.expires_at is None else epoch_seconds(row.expires_at),
            last_active_at=epoch_seconds(row.last_active_at),
            metadata=dict(row.metadata_ or {}),
            embedding_model=row.embedding_model,
            embedding_dimension=row.embedding_dimension,
            visibility=_visibility(row),
            reindex=None
            if last_reindex is None
            else LastReindex.model_validate({"id": last_reindex[0], "status": last_reindex[1]}),
        )


def _visibility(row: VectorStore | ForgottenVectorStore) -> Visibility:
    return "private" if row.visibility == VectorStoreVisibility.PRIVATE else "workspace"


class VectorStoreList(BaseModel):
    object: Literal["list"] = "list"
    data: list[VectorStoreObject]
    first_id: str | None
    last_id: str | None
    has_more: bool


class VectorStoreDeleted(BaseModel):
    id: str
    object: Literal["vector_store.deleted"] = "vector_store.deleted"
    deleted: bool = True


class VectorStoreFileCreateRequest(BaseModel):
    file_id: Text = Field(min_length=1, max_length=255)
    attributes: Attributes | None = None
    chunking_strategy: ChunkingStrategyRequest | None = None

    @model_validator(mode="after")
    def _bounded_attributes(self) -> Self:
        _check_pairs(self.attributes, label="attributes")
        return self


class VectorStoreFileUpdateRequest(BaseModel):
    """OpenAI's update request for an attached file: its attributes, replaced whole. ``null`` clears them."""

    attributes: Attributes | None

    @model_validator(mode="after")
    def _bounded_attributes(self) -> Self:
        _check_pairs(self.attributes, label="attributes")
        return self


class LastError(BaseModel):
    code: Literal["server_error", "unsupported_file", "invalid_file"]
    message: str


class VectorStoreFileObject(BaseModel):
    """One attached file in OpenAI's vector store file shape. ``id`` is the file's own id."""

    id: str
    object: Literal["vector_store.file"] = "vector_store.file"
    usage_bytes: int
    created_at: int
    vector_store_id: str
    status: Literal["in_progress", "completed", "failed", "cancelled"]
    last_error: LastError | None
    chunking_strategy: StaticChunkingStrategy
    attributes: ShownAttributes | None

    @classmethod
    def of(cls, row: VectorStoreFile) -> Self:
        last_error = None
        if row.last_error_code is not None:
            last_error = LastError.model_validate(
                {"code": row.last_error_code, "message": row.last_error_message or ""}
            )
        return cls.model_validate(
            {
                "id": row.file_id,
                "usage_bytes": row.usage_bytes,
                "created_at": epoch_seconds(row.created_at),
                "vector_store_id": row.vector_store_id,
                "status": row.status,
                "last_error": last_error,
                "chunking_strategy": row.chunking_strategy,
                "attributes": row.attributes,
            }
        )


class VectorStoreFileList(BaseModel):
    object: Literal["list"] = "list"
    data: list[VectorStoreFileObject]
    first_id: str | None
    last_id: str | None
    has_more: bool


class VectorStoreFileDeleted(BaseModel):
    id: str
    object: Literal["vector_store.file.deleted"] = "vector_store.file.deleted"
    deleted: bool = True


class ReindexTarget(BaseModel):
    embedding_model: Text = Field(
        min_length=1, max_length=255, description="The embedding model to move the store to, as provider:model."
    )
    embedding_dimension: int | None = Field(
        default=None,
        ge=1,
        le=65536,
        description="The dimension to ask the model for. Omit it for the model's own.",
    )


class VectorStoreReindexCreateRequest(ReindexTarget):
    skip_failed_files: bool = Field(
        default=False,
        description=(
            "Leave out files that cannot be brought over, as long as they are no more than one in ten. By default any "
            "such file pauses the re-index before the store changes."
        ),
    )


class VectorStoreReindexResumeRequest(BaseModel):
    skip_failed_files: bool = Field(
        default=False,
        description=(
            "Go on without the files that failed before this pause. By default they are tried again. One that fails "
            "later pauses the re-index again, unless it was started with `skip_failed_files`: that allowance holds "
            "throughout, and no resume changes it."
        ),
    )
    retry_skipped_files: bool = Field(
        default=False,
        description="Try the files an earlier resume skipped again. By default they stay skipped.",
    )


class EmbeddingSettings(BaseModel):
    embedding_model: str
    embedding_dimension: int | None


class ReindexError(BaseModel):
    """Why a re-index is paused or has failed. ``code`` is for programs, ``message`` says what to do."""

    code: Literal[
        "api_key",
        "budget",
        "access",
        "embedding_model",
        "embedding_dimension",
        "vector_database",
        "files_failed",
        "nothing_to_change",
        "unexpected",
    ]
    message: str


class SearchAccess(BaseModel):
    """How many of the workspace's keys can search the store now, and how many of those may not call the new model:
    they lose search when the store moves.
    """

    active_keys: int
    keys_without_model: int


def tokens_of(text_bytes: int) -> int:
    return -(-text_bytes // 4)


def _usd(amount: Decimal | None) -> str | None:
    return None if amount is None else f"{quantize_cost(amount):.6f}"


class VectorStoreReindexEstimate(BaseModel):
    """What re-indexing a store would take. Nothing is started, sent or spent."""

    model_config = ConfigDict(populate_by_name=True)

    object: Literal["vector_store.reindex.estimate"] = "vector_store.reindex.estimate"
    vector_store_id: str
    from_: EmbeddingSettings = Field(alias="from")
    to: EmbeddingSettings
    file_count: int = Field(description="The files left to embed.")
    estimated_tokens: int = Field(description="Their text at about four bytes a token, overlap included.")
    estimated_cost_usd: str | None = Field(
        description=(
            "Null where the model has no known price. A deployment that requires prices then refuses the start (402)."
        )
    )
    estimated_index_bytes: int | None = Field(
        description=(
            "The text and vectors the new index will hold, before what the database adds. Null when "
            "embedding_dimension is left out."
        )
    )
    passages_split_above_tokens: int | None = Field(
        description=(
            "Passages longer than this are cut for the new model. Null where its limit is not known; the re-index "
            "then finds it out first."
        )
    )
    search_access: SearchAccess | None

    @classmethod
    def of(
        cls,
        store: VectorStore,
        target: ReindexTarget,
        *,
        files: int,
        chunks: int,
        text_bytes: int,
        cost: Decimal | None,
        text_limit: int | None,
        search_access: SearchAccess | None,
    ) -> Self:
        dimension = target.embedding_dimension
        return cls.model_validate(
            {
                "vector_store_id": store.id,
                "from": {
                    "embedding_model": store.embedding_model,
                    "embedding_dimension": store.embedding_dimension,
                },
                "to": {"embedding_model": target.embedding_model, "embedding_dimension": dimension},
                "file_count": files,
                "estimated_tokens": tokens_of(text_bytes),
                "estimated_cost_usd": _usd(cost),
                "estimated_index_bytes": None if dimension is None else text_bytes + chunks * dimension * 4,
                "passages_split_above_tokens": text_limit,
                "search_access": search_access,
            }
        )


class VectorStoreReindexFile(BaseModel):
    """One file of a re-index. ``id`` is the file's own id. ``skipped`` says a failed one is left out for good, unless a
    resume asks for it again.
    """

    id: str
    object: Literal["vector_store.reindex.file"] = "vector_store.reindex.file"
    created_at: int
    vector_store_id: str
    reindex_id: str
    status: Literal["in_progress", "completed", "failed", "cancelled"]
    skipped: bool
    last_error: LastError | None


class VectorStoreReindexFileList(BaseModel):
    object: Literal["list"] = "list"
    data: list[VectorStoreReindexFile]
    first_id: str | None
    last_id: str | None
    has_more: bool


class VectorStoreReindexObject(BaseModel):
    """One re-index of a store. ``old_index_kept_until`` is null while there is no old index to delete, and again once
    it is deleted or the store went back to it. ``rolls_back`` is the id of the re-index this one undoes, null for any
    other. ``search_access`` is only on the answer to a start or a ``roll_back``, a repeated one too, and null when
    the model does not resolve.
    """

    model_config = ConfigDict(populate_by_name=True)

    id: str
    object: Literal["vector_store.reindex"] = "vector_store.reindex"
    created_at: int
    vector_store_id: str
    status: ReindexStatus
    rolls_back: str | None
    from_: EmbeddingSettings = Field(alias="from")
    to: EmbeddingSettings
    file_counts: FileCounts
    skip_failed_files: bool = Field(
        description=(
            "Whether it was started to leave out files that cannot be brought over, up to one in ten. Asking again "
            "for a re-index under way does not change it."
        )
    )
    estimated_cost_usd: str | None = Field(
        description="What the start expected the whole re-index to cost. Null where the model had no known price."
    )
    cost_usd: str | None = Field(
        description="What its embedding calls have cost so far. Null while none of them had a price."
    )
    error: ReindexError | None
    completed_at: int | None
    old_index_kept_until: int | None
    search_access: SearchAccess | None = None

    @classmethod
    def of(cls, row: VectorStoreReindex, *, counts: FileCounts, search_access: SearchAccess | None = None) -> Self:
        kept = row.old_index_kept_until if row.old_index_removed_at is None else None
        return cls.model_validate(
            {
                "id": row.id,
                "created_at": epoch_seconds(row.created_at),
                "vector_store_id": row.vector_store_id,
                "status": row.status,
                "rolls_back": row.rolls_back,
                "from": {
                    "embedding_model": row.from_embedding_model,
                    "embedding_dimension": row.from_embedding_dimension,
                },
                "to": {"embedding_model": row.to_embedding_model, "embedding_dimension": row.to_embedding_dimension},
                "file_counts": counts,
                "skip_failed_files": row.skip_failed_files,
                "estimated_cost_usd": _usd(row.estimated_cost),
                "cost_usd": _usd(row.cost),
                "error": None if row.reason is None else {"code": row.reason, "message": row.error or ""},
                "completed_at": None if row.completed_at is None else epoch_seconds(row.completed_at),
                "old_index_kept_until": None if kept is None else epoch_seconds(kept),
                "search_access": search_access,
            }
        )


class VectorStoreReindexList(BaseModel):
    object: Literal["list"] = "list"
    data: list[VectorStoreReindexObject]
    first_id: str | None
    last_id: str | None
    has_more: bool


class StoreStandings(BaseModel):
    """How the stores the key reaches stand towards a model. Stores being deleted are not counted."""

    to_move: int = Field(description="On another model or dimension, with no re-index under way.")
    moving: int = Field(description="Being re-indexed to this model, paused included.")
    moving_elsewhere: int = Field(
        description="Being re-indexed to another model or dimension. A start leaves these alone."
    )
    on_model: int = Field(description="Already on this model and dimension.")
    total: int


class StoreMoveSize(BaseModel):
    file_count: int
    estimated_tokens: int
    estimated_cost_usd: str | None = Field(
        description=(
            "Null where the model has no known price. A deployment that requires prices then refuses the start (402)."
        )
    )

    @classmethod
    def of(cls, *, files: int, text_bytes: int, cost: Decimal | None) -> Self:
        return cls(file_count=files, estimated_tokens=tokens_of(text_bytes), estimated_cost_usd=_usd(cost))


StoreStanding = Literal["to_move", "moving", "moving_elsewhere", "on_model"]


class WorkspaceReindexStore(BaseModel):
    """One store in a re-index of the whole workspace. ``reindex`` is the one under way, whatever its target."""

    model_config = ConfigDict(populate_by_name=True)

    vector_store_id: str
    name: str | None
    standing: StoreStanding
    from_: EmbeddingSettings = Field(alias="from", description="What the store uses now.")
    reindex: LastReindex | None
    estimate: StoreMoveSize | None = Field(
        description="What moving it would take. Only in an estimate, and only for a store still to move."
    )

    @classmethod
    def of(
        cls,
        *,
        store_id: str,
        name: str | None,
        standing: StoreStanding,
        uses: EmbeddingSettings,
        reindex: tuple[str, str] | None,
        estimate: StoreMoveSize | None,
    ) -> Self:
        return cls.model_validate(
            {
                "vector_store_id": store_id,
                "name": name,
                "standing": standing,
                "from": uses,
                "reindex": None if reindex is None else {"id": reindex[0], "status": reindex[1]},
                "estimate": estimate,
            }
        )


class WorkspaceReindexEstimate(BaseModel):
    """What moving every store the key reaches would take. The totals are of the stores still to move, whichever page
    is asked for. Nothing is started, sent or spent.
    """

    object: Literal["vector_store.workspace_reindex.estimate"] = "vector_store.workspace_reindex.estimate"
    to: EmbeddingSettings
    store_counts: StoreStandings
    file_count: int
    estimated_tokens: int = Field(description="Their text at about four bytes a token, overlap included.")
    estimated_cost_usd: str | None = Field(
        description=(
            "Null where the model has no known price. A deployment that requires prices then refuses the start (402)."
        )
    )
    estimated_index_bytes: int | None = Field(
        description=(
            "The text and vectors the new indexes will hold, before what the database adds. Null when "
            "embedding_dimension is left out."
        )
    )
    passages_split_above_tokens: int | None = Field(
        description="Passages longer than this are cut for the new model. Null where its limit is not known."
    )
    search_access: SearchAccess | None
    data: list[WorkspaceReindexStore]
    first_id: str | None
    last_id: str | None
    has_more: bool

    @classmethod
    def of(
        cls,
        target: ReindexTarget,
        *,
        counts: StoreStandings,
        files: int,
        chunks: int,
        text_bytes: int,
        cost: Decimal | None,
        text_limit: int | None,
        search_access: SearchAccess | None,
        stores: list[WorkspaceReindexStore],
        has_more: bool,
    ) -> Self:
        dimension = target.embedding_dimension
        return cls(
            to=EmbeddingSettings(embedding_model=target.embedding_model, embedding_dimension=dimension),
            store_counts=counts,
            file_count=files,
            estimated_tokens=tokens_of(text_bytes),
            estimated_cost_usd=_usd(cost),
            estimated_index_bytes=None if dimension is None else text_bytes + chunks * dimension * 4,
            passages_split_above_tokens=text_limit,
            search_access=search_access,
            data=stores,
            first_id=stores[0].vector_store_id if stores else None,
            last_id=stores[-1].vector_store_id if stores else None,
            has_more=has_more,
        )


class ReindexRefusal(BaseModel):
    """Why a store is left as it was. ``store_busy`` (something else was changing it) and ``check_unavailable`` (what
    the key may spend could not be checked) pass. ``server_error`` may pass, so it is worth a few more tries. Any
    other code is what an embeddings call would be refused with.
    """

    code: str
    message: str


class WorkspaceReindexRefusal(BaseModel):
    vector_store_id: str
    refusal: ReindexRefusal


class WorkspaceReindexStart(BaseModel):
    """What a start of the whole workspace did. ``store_counts`` and ``data`` are as the stores stand after it. With
    ``to_move`` above zero, some are left: the same call starts those, unless it started none and ``refusals`` has
    nothing but ``server_error`` after a few tries.
    """

    object: Literal["vector_store.workspace_reindex"] = "vector_store.workspace_reindex"
    to: EmbeddingSettings
    started: int = Field(description="The re-indexes this call started.")
    refusals: list[WorkspaceReindexRefusal] = Field(
        description=(
            "The stores this call tried and could not start, those that only have to wait first, 500 at most. They "
            "are still `to_move`."
        )
    )
    store_counts: StoreStandings
    estimated_cost_usd: str | None = Field(
        description="What the re-indexes this call started are expected to cost. Null where the model has no known "
        "price, and when none was started."
    )
    search_access: SearchAccess | None
    data: list[WorkspaceReindexStore]
    first_id: str | None
    last_id: str | None
    has_more: bool

    @classmethod
    def of(
        cls,
        target: ReindexTarget,
        *,
        started: int,
        refusals: list[WorkspaceReindexRefusal],
        counts: StoreStandings,
        cost: Decimal | None,
        search_access: SearchAccess | None,
        stores: list[WorkspaceReindexStore],
        has_more: bool,
    ) -> Self:
        return cls(
            to=EmbeddingSettings(
                embedding_model=target.embedding_model, embedding_dimension=target.embedding_dimension
            ),
            started=started,
            refusals=refusals,
            store_counts=counts,
            estimated_cost_usd=_usd(cost),
            search_access=search_access,
            data=stores,
            first_id=stores[0].vector_store_id if stores else None,
            last_id=stores[-1].vector_store_id if stores else None,
            has_more=has_more,
        )


class WorkspaceReindexResumeStore(BaseModel):
    vector_store_id: str
    reindex_id: str
    resumed: bool
    refusal: ReindexRefusal | None = Field(description="Null when it was resumed, even if it has paused again since.")


class WorkspaceReindexResume(BaseModel):
    """What a resume of every paused re-index did. With ``left`` above zero, the same call resumes those. Stop at zero,
    or when ``left`` has not fallen from one call to the next: then list the paused ones with ``filter=paused`` and act
    on the ``error`` of each. Those ``refused`` wait until what ``data`` says of them is put right.
    """

    object: Literal["vector_store.workspace_reindex.resume"] = "vector_store.workspace_reindex.resume"
    resumed: int = Field(description="The re-indexes this call resumed.")
    refused: int = Field(description="Those that stay paused until the reason `data` gives is put right.")
    left: int = Field(
        description=(
            "Those still paused that another call may resume: not reached in time, held up for a reason that "
            "passes, refused when their store grew during the call, or paused since this one began, those it resumed "
            "included."
        )
    )
    data: list[WorkspaceReindexResumeStore] = Field(
        description=(
            "Those refused, then those only held up, then those resumed, 500 at most. The counts are of them all."
        )
    )


# What the stored column holds.
MAX_API_BASE_CHARS = 1024
_PASSWORD_IN_ADDRESS = (
    "The password in a PostgreSQL address is stored as `api_key` is, encrypted, and never shown again."
)
_CA_CERTIFICATE = (
    "PostgreSQL only: the PEM certificates of the authority that signed the database server's certificate, for one "
    "that public authorities do not vouch for, as Amazon RDS and Supabase use. Certificates only, never a private key. "
    "They replace the public authorities for this connection."
)
# An empty certificate is none, as an empty key is no key.
CaCertificate = Annotated[Text | None, BeforeValidator(lambda value: None if value == "" else value)]


class VectorDatabaseConnectionWrite(BaseModel):
    """A workspace's vector database, as a person connects it."""

    model_config = ConfigDict(extra="forbid")

    provider: Text = Field(
        min_length=1,
        max_length=64,
        description=(
            "The any-vector provider: qdrant, pinecone, or pgvector where the deployment sets "
            "`vector_store_workspace_postgres_enabled`."
        ),
    )
    api_base: Text | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_API_BASE_CHARS,
        description=(
            "The database's URL, such as `https://host:6333` for Qdrant or `postgresql://user@host:5432/database` for "
            f"PostgreSQL. It must reach public addresses only. {_PASSWORD_IN_ADDRESS} Leave it out for pinecone, which "
            "has one address; every other provider needs it."
        ),
    )
    region: Text | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "Where Otari creates indexes, as cloud/region, for a provider that has regions. Left out, pinecone uses "
            "aws/us-east-1."
        ),
    )
    api_key: DatabaseKey = Field(
        default=None,
        max_length=4096,
        description="The database's key, if it takes one. For PostgreSQL, the user's password, which it requires.",
    )
    ca_certificate: CaCertificate = Field(
        default=None, max_length=MAX_CA_CERTIFICATE_CHARS, description=_CA_CERTIFICATE
    )
    default_embedding_model: Text | None = Field(default=None, min_length=1, max_length=255)
    default_embedding_dimension: int | None = Field(default=None, ge=1, le=65536)


class VectorDatabaseConnectionUpdate(BaseModel):
    """A change to a connection. Only the fields sent change; ``null`` clears an optional one.

    A new ``api_base`` on a connection that holds a key needs that key again in the
    same request, since the next call would send it to the new address.
    """

    model_config = ConfigDict(extra="forbid")

    provider: Text | None = Field(default=None, min_length=1, max_length=64)
    api_base: Text | None = Field(default=None, min_length=1, max_length=MAX_API_BASE_CHARS)
    region: Text | None = Field(
        default=None, min_length=1, max_length=64, description="Applies to indexes created from now on."
    )
    api_key: DatabaseKey = Field(default=None, max_length=4096)
    ca_certificate: CaCertificate = Field(
        default=None, max_length=MAX_CA_CERTIFICATE_CHARS, description=_CA_CERTIFICATE
    )
    default_embedding_model: Text | None = Field(default=None, min_length=1, max_length=255)
    default_embedding_dimension: int | None = Field(default=None, ge=1, le=65536)


class ConnectionProbe(BaseModel):
    """What the last connection test found. ``error`` is an any-vector error tag, never the database's text."""

    tested_at: datetime | None
    ok: bool | None
    error: str | None
    capabilities: list[str] | None


_FORMER_KEY_IN_USE = (
    "Data of deleted stores, or an empty collection a file was about to use, is still being removed with the address "
    "and key this connection had before. Keep that key valid for a day, or what is left is listed with the forgotten "
    "stores."
)


class VectorDatabaseConnectionPublic(BaseModel):
    """A workspace's connection as it is shown: never the key, only its last four characters."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    provider: str
    api_base: str
    region: str | None
    has_api_key: bool
    last4: str | None
    has_ca_certificate: bool
    default_embedding_model: str | None
    default_embedding_dimension: int | None
    last_probe: ConnectionProbe
    created_at: datetime
    updated_at: datetime
    notice: str | None = Field(
        default=None, description="What still depends on the settings a change just replaced. Null anywhere else."
    )

    @classmethod
    def of(cls, row: VectorDatabaseConnection, *, former_key_in_use: bool = False) -> Self:
        return cls(
            id=row.id,
            workspace_id=row.workspace_id,
            provider=row.provider,
            api_base=row.api_base,
            region=row.region,
            has_api_key=row.encrypted_api_key is not None,
            # Only beside a key that is still stored, so a suffix never outlives the key it came from.
            last4=row.last4 if row.encrypted_api_key is not None else None,
            has_ca_certificate=row.ca_certificate is not None,
            default_embedding_model=row.default_embedding_model,
            default_embedding_dimension=row.default_embedding_dimension,
            last_probe=ConnectionProbe(
                tested_at=None if row.last_probe_at is None else _as_utc(row.last_probe_at),
                ok=row.last_probe_ok,
                error=row.last_probe_error,
                capabilities=row.capabilities,
            ),
            created_at=_as_utc(row.created_at),
            updated_at=_as_utc(row.updated_at),
            notice=_FORMER_KEY_IN_USE if former_key_in_use else None,
        )


class ForgottenVectorStorePublic(BaseModel):
    """What Otari left in a vector database and no longer tries to delete: where the chunks may still be, and who
    forgot them when.

    A workspace manager forgetting a store leaves a record with ``reason`` null and ``forgotten_by`` the manager.
    A removal Otari gave up on leaves one with ``forgotten_by`` ``otari`` and ``reason`` saying why:
    ``connection_removed`` (the workspace's connection was gone with nothing kept of it), ``database_changed`` (the
    deployment's database is no longer the store's), ``database_not_allowed`` (the deployment does not allow
    workspaces a database of this kind, so it was not contacted) or ``unreachable`` (the database could not be
    reached for a day). With ``file_id`` set, the record is of that file's chunks in the
    listed collections, those whose ``ingestion_id`` is one of ``generations``; without, of the collections whole.

    ``api_base`` is the connection's, without any query, fragment or user info it carried. For a store on a former
    deployment database there is no connection: ``connection_id`` and ``api_base`` are null, and ``provider``
    is the only address it gives. ``visibility`` and ``created_by`` are the store's when it was forgotten;
    ``created_by`` is shown to workspace owners and admins only, and null for anyone else. The name of a private
    store is never recorded, so ``vector_store_name`` is null for one as it is for a store never named.
    """

    id: uuid.UUID
    workspace_id: uuid.UUID
    vector_store_id: str
    vector_store_name: str | None
    visibility: Visibility
    created_by: str | None
    connection_id: uuid.UUID | None
    provider: str
    api_base: str | None
    collection_names: list[str]
    forgotten_by: str
    forgotten_at: datetime
    file_id: str | None = None
    generations: list[str] | None = None
    reason: RemovalGivenUp | None = None

    @classmethod
    def of(cls, row: ForgottenVectorStore, *, names_creator: bool) -> Self:
        return cls(
            id=row.id,
            workspace_id=row.workspace_id,
            vector_store_id=row.vector_store_id,
            vector_store_name=row.vector_store_name,
            visibility=_visibility(row),
            created_by=row.created_by if names_creator else None,
            connection_id=row.connection_id,
            provider=row.provider,
            api_base=row.api_base,
            collection_names=list(row.collection_names),
            forgotten_by=row.forgotten_by,
            forgotten_at=_as_utc(row.forgotten_at),
            file_id=row.file_id,
            generations=None if row.generations is None else list(row.generations),
            reason=None if row.reason is None else RemovalGivenUp(row.reason),
        )


class ForgottenVectorStoreList(BaseModel):
    """One page of records, in the shape the vector store lists use: ids are the records' own."""

    data: list[ForgottenVectorStorePublic]
    first_id: str | None
    last_id: str | None
    has_more: bool


class ManagedVectorStore(BaseModel):
    """What a workspace manager is shown of a store, whatever its visibility: that it exists, never its files.

    ``name`` is null for a private store: its creator chose the name, and a
    manager needs the id, size and creator to decide on a delete, not what the
    store is about. ``created_by`` is the user whose key created it, null for a store made
    before that was recorded or whose creator's account was deleted.
    """

    id: str
    name: str | None
    visibility: Visibility
    created_by: str | None
    created_at: int
    embedding_model: str
    usage_bytes: int
    file_count: int

    @classmethod
    def of(cls, row: VectorStore, *, file_count: int, usage_bytes: int) -> Self:
        return cls(
            id=row.id,
            name=row.name if row.visibility == VectorStoreVisibility.WORKSPACE.value else None,
            visibility=_visibility(row),
            created_by=row.created_by,
            created_at=epoch_seconds(row.created_at),
            embedding_model=row.embedding_model,
            usage_bytes=usage_bytes,
            file_count=file_count,
        )


class ManagedVectorStoreList(BaseModel):
    """One page of a workspace's stores as its managers see them, in the vector store lists' shape."""

    object: Literal["list"] = "list"
    data: list[ManagedVectorStore]
    first_id: str | None
    last_id: str | None
    has_more: bool


# Search, in OpenAI's shapes. ``search_mode`` on the request and the page is Otari's own.

_FilterNumber = StrictInt | Annotated[StrictFloat, Field(allow_inf_nan=False)]
ComparisonValue = _StrictText | StrictBool | _FilterNumber | list[_StrictText | _FilterNumber]


class ComparisonFilter(BaseModel):
    """OpenAI's comparison filter: one attribute ``key`` compared with ``value`` by ``type``."""

    model_config = ConfigDict(extra="forbid")

    key: Text = Field(min_length=1, max_length=_MAX_KEY_LENGTH, description="The file attribute to compare.")
    type: Literal["eq", "ne", "gt", "gte", "lt", "lte", "in", "nin"] = Field(
        default="eq", description="Only eq and in are supported; the others are refused with 400."
    )
    value: ComparisonValue


class CompoundFilter(BaseModel):
    """OpenAI's compound filter: ``filters`` joined by ``and`` or ``or``, each a comparison or another compound."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["and", "or"]
    filters: list["ComparisonFilter | CompoundFilter"] = Field(min_length=1)


SearchFilter = ComparisonFilter | CompoundFilter


class RankingOptions(BaseModel):
    """OpenAI's ranking options. Otari has no re-ranker, so every ``ranker`` means the database's own order."""

    model_config = ConfigDict(extra="forbid")

    ranker: Literal["auto", "none", "default-2024-11-15"] = "auto"
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)


class VectorStoreSearchRequest(BaseModel):
    """OpenAI's vector store search request, with Otari's ``search_mode``."""

    model_config = ConfigDict(extra="forbid")

    query: Text | list[Text] = Field(
        description="The text to search for, at most 8000 characters. A list may hold one string only."
    )
    max_num_results: int = Field(default=10, ge=1, le=50)
    filters: SearchFilter | None = Field(
        default=None, description="A filter on the files' attributes, as they are now."
    )
    ranking_options: RankingOptions | None = None
    rewrite_query: bool = Field(default=False, description="Not supported: true is refused with 400.")
    search_mode: Literal["auto", "hybrid", "vector"] = Field(
        default="auto",
        description=(
            "Otari's own. auto runs hybrid search where the database supports it and no positive score_threshold "
            "is set, and vector search otherwise; hybrid and vector force one, and hybrid is refused with 400 "
            "where the database cannot run it or a positive score_threshold is set."
        ),
    )


class VectorStoreSearchContent(BaseModel):
    type: Literal["text"] = "text"
    text: ShownText


class VectorStoreSearchResult(BaseModel):
    """One matching chunk. A file with several matching chunks appears once per chunk."""

    file_id: str
    filename: ShownText
    score: float = Field(description="Higher is better, between 0 and 1. Hybrid scores are a rank fusion's.")
    attributes: ShownAttributes | None
    content: list[VectorStoreSearchContent]


class VectorStoreSearchResultsPage(BaseModel):
    object: Literal["vector_store.search_results.page"] = "vector_store.search_results.page"
    search_query: list[str]
    data: list[VectorStoreSearchResult]
    has_more: bool = False
    next_page: str | None = None
    search_mode: Literal["hybrid", "vector"] | None = Field(
        description="Otari's own: the search that ran, or null where none ran because the store had nothing to search."
    )
    incomplete: bool = Field(
        default=False,
        description=(
            "Otari's own: true when more chunks may match than are returned, because the search reached the 200 "
            "chunks it looks at before finding max_num_results, a file the filter still selects was ingested again "
            "while it ran (except in a store past the file limits, where the files are not named to the database), "
            "or checking the hits reached its one-second limit before max_num_results were found while the "
            "database could have had more."
        ),
    )
