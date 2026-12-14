"""Request and response models of the vector-stores domain.

The store and file shapes are OpenAI's, so a stock OpenAI client reads them,
with two additions on a store: ``embedding_model`` and ``embedding_dimension``,
which say what the store is pinned to. The connection shapes are Otari's own,
and never carry the database's key.
"""

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator

from gateway.models.vector_stores import VectorDatabaseConnection, VectorStore, VectorStoreFile

# OpenAI's bounds on a store's metadata and a file's attributes.
_MAX_PAIRS = 16
_MAX_KEY_LENGTH = 64
_MAX_VALUE_LENGTH = 512

# The chunking a file gets when its request asks for ``auto`` or names none: about 400 tokens, 15% overlap.
DEFAULT_MAX_CHUNK_SIZE_TOKENS = 400
DEFAULT_CHUNK_OVERLAP_TOKENS = 60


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


Metadata = dict[str, Annotated[str, Field(max_length=_MAX_VALUE_LENGTH)]]
Attributes = dict[str, StrictStr | StrictInt | StrictFloat | StrictBool]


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


class VectorStoreCreateRequest(BaseModel):
    """OpenAI's create request, plus the embedding model the store is pinned to."""

    name: str | None = Field(default=None, max_length=512)
    file_ids: list[str] | None = Field(default=None, max_length=100)
    expires_after: ExpiresAfter | None = None
    chunking_strategy: ChunkingStrategyRequest | None = None
    metadata: Metadata | None = None
    embedding_model: str | None = Field(
        default=None,
        min_length=1,
        max_length=255,
        description=(
            "The embedding model the store is pinned to, as provider:model. Defaults to the workspace's "
            "connection's default, then the deployment's. It cannot be changed later."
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

    @model_validator(mode="after")
    def _bounded_metadata(self) -> Self:
        _check_pairs(self.metadata, label="metadata")
        return self


class VectorStoreUpdateRequest(BaseModel):
    """OpenAI's modify request. ``embedding_model`` and ``embedding_dimension`` are accepted only to be refused."""

    name: str | None = Field(default=None, max_length=512)
    expires_after: ExpiresAfter | None = None
    metadata: Metadata | None = None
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
    metadata: dict[str, str]
    embedding_model: str
    embedding_dimension: int | None

    @classmethod
    def of(cls, row: VectorStore, *, counts: FileCounts, usage_bytes: int, now: datetime) -> Self:
        """Build the shape from a store's row and the tally of its files."""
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
        )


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
    file_id: str = Field(min_length=1, max_length=255)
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
    attributes: Attributes | None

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


class VectorDatabaseConnectionWrite(BaseModel):
    """A workspace's vector database, as a person connects it."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1, max_length=64, description="The any-vector provider, such as qdrant.")
    api_base: str = Field(
        min_length=1,
        max_length=1024,
        description="The database's URL. It must reach public addresses only.",
    )
    api_key: str | None = Field(default=None, max_length=4096, description="The database's key, if it takes one.")
    default_embedding_model: str | None = Field(default=None, min_length=1, max_length=255)
    default_embedding_dimension: int | None = Field(default=None, ge=1, le=65536)


class VectorDatabaseConnectionUpdate(BaseModel):
    """A change to a connection. Only the fields sent change; ``null`` clears an optional one.

    A new ``api_base`` on a connection that holds a key needs that key again in the
    same request, since the next call would send it to the new address.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str | None = Field(default=None, min_length=1, max_length=64)
    api_base: str | None = Field(default=None, min_length=1, max_length=1024)
    api_key: str | None = Field(default=None, max_length=4096)
    default_embedding_model: str | None = Field(default=None, min_length=1, max_length=255)
    default_embedding_dimension: int | None = Field(default=None, ge=1, le=65536)


class ConnectionProbe(BaseModel):
    """What the last connection test found. ``error`` is an any-vector error tag, never the database's text."""

    tested_at: datetime | None
    ok: bool | None
    error: str | None
    capabilities: list[str] | None


class VectorDatabaseConnectionPublic(BaseModel):
    """A workspace's connection as it is shown: never the key, only its last four characters."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    provider: str
    api_base: str
    has_api_key: bool
    last4: str | None
    default_embedding_model: str | None
    default_embedding_dimension: int | None
    last_probe: ConnectionProbe
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, row: VectorDatabaseConnection) -> Self:
        return cls(
            id=row.id,
            workspace_id=row.workspace_id,
            provider=row.provider,
            api_base=row.api_base,
            has_api_key=row.encrypted_api_key is not None,
            last4=row.last4,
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
        )


# Search, in OpenAI's shapes. ``search_mode`` on the request and the page is Otari's own.

ComparisonValue = StrictStr | StrictBool | StrictInt | StrictFloat | list[StrictStr | StrictInt | StrictFloat]


class ComparisonFilter(BaseModel):
    """OpenAI's comparison filter: one attribute ``key`` compared with ``value`` by ``type``."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=_MAX_KEY_LENGTH, description="The file attribute to compare.")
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

    query: str | list[str] = Field(
        description="The text to search for, at most 8000 characters. A list may hold one string only."
    )
    max_num_results: int = Field(default=10, ge=1, le=50)
    filters: SearchFilter | None = Field(default=None, description="A filter on the attributes of the files.")
    ranking_options: RankingOptions | None = None
    rewrite_query: bool = Field(default=False, description="Not supported: true is refused with 400.")
    search_mode: Literal["auto", "hybrid", "vector"] = Field(
        default="auto",
        description=(
            "Otari's own. auto runs hybrid search where the database supports it and no score_threshold is set, "
            "and vector search otherwise; hybrid and vector force one, and hybrid is refused with 400 where the "
            "database cannot run it or a score_threshold is set."
        ),
    )


class VectorStoreSearchContent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class VectorStoreSearchResult(BaseModel):
    """One matching chunk. A file with several matching chunks appears once per chunk."""

    file_id: str
    filename: str
    score: float = Field(description="Higher is better, between 0 and 1. Hybrid scores are a rank fusion's.")
    attributes: Attributes | None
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
