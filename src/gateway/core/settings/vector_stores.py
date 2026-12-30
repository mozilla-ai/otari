from typing import Annotated, Self
from urllib.parse import urlsplit

import idna
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from any_vector import AnyVector
from any_vector.postgres import PostgresAddress
from gateway.core.settings_view import OMITTED, SECRET, SettingsGroup, Shown

# How many files a dedicated worker takes at once unless told otherwise.
WORKER_CONCURRENCY = 8


def hosted_provider_at(address: str) -> str | None:
    """The hosted provider whose own host ``address`` names, whatever its scheme, port or path.

    Raises:
        ValueError: the host is not a name an HTTP client could look up.
    """
    host = urlsplit(address.strip()).hostname or ""
    if not host.isascii():
        # An HTTP client reads other characters as these, such as an ideographic full stop as a dot.
        try:
            host = idna.encode(host, uts46=True).decode("ascii")
        except (idna.IDNAError, UnicodeError):
            raise ValueError("the host is not a valid name") from None
    host = host.rstrip(".")
    for provider in AnyVector.get_supported_providers():
        fixed = AnyVector.get_provider_metadata(provider).default_api_base
        if fixed is not None and urlsplit(fixed).hostname == host:
            return provider
    return None


class VectorStoreSettings(BaseModel):
    vector_store_database_provider: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "The any-vector provider of the vector database this deployment's vector stores use when a workspace "
            "has not connected its own: qdrant, pgvector or pinecone. Unset, a workspace must connect one."
        ),
    )
    vector_store_database_url: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "The URL of that database. Set by the operator, so it may be a private address, unlike the URL a "
            "workspace connects, which must be public. For pgvector it is postgresql://user@host:5432/database, "
            "where sslmode, sslrootcert and schema may follow as parameters. The server's certificate is verified "
            "unless sslmode says otherwise, and the tables go in the schema otari unless schema names another. Leave "
            "it unset for pinecone, which has one address."
        ),
    )
    vector_store_database_api_key: Annotated[str | None, SECRET] = Field(
        default=None,
        description="The key of that database, if it takes one. For pgvector, the user's password.",
    )
    vector_store_database_region: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        max_length=64,
        description=(
            "Where Otari creates indexes on that database, for a provider that has regions, as cloud/region. Unset, "
            "pinecone uses aws/us-east-1. A change applies to new indexes only."
        ),
    )
    vector_store_database_name: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "A stable name for that database, such as shared-qdrant. A store records the database it was made on "
            "by this name when it is set, so the URL's host, port or scheme can change while the name stays. "
            "Unset, a store records the URL itself, and changing it strands the stores made before. Stores recorded "
            "by the URL configured move to the name when an instance starts with it; change the URL only once every "
            "instance runs with the name. Required for pinecone, where every project has the same URL: give it another "
            "value with a key of another project."
        ),
    )
    vector_store_workspace_postgres_enabled: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Whether a workspace may connect a PostgreSQL database of its own (pgvector). Turn it on only where you "
            "trust the database servers your workspaces connect, such as one team's own gateway. Off, such a "
            "connection is refused and one already stored is not used. The deployment's own database is unaffected."
        ),
    )
    vector_store_default_embedding_model: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        min_length=1,
        max_length=255,
        # No NUL character, as for the model a store's create request names.
        pattern=r"^[^\x00]*$",
        description=(
            "The embedding model a vector store is pinned to when neither the request nor its workspace's "
            "connection names one, as provider:model."
        ),
    )
    vector_store_default_embedding_dimension: Annotated[int | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        ge=1,
        le=65536,
        description=(
            "The dimension of that model's vectors, which lets a new store create its collection at once. Change "
            "or unset it whenever the model changes: it is read as the new model's."
        ),
    )
    vector_store_search_timeout_sec: Annotated[float, Shown(SettingsGroup.TOOLS)] = Field(
        default=30.0,
        gt=0,
        allow_inf_nan=False,
        description=(
            "The longest the vector database part of one search may take, every call it makes included, closing "
            "the connection afterwards aside. A search that runs over before its query is embedded answers 504 "
            "unbilled; one that runs over after answers 504 and its query is still billed."
        ),
    )

    vector_store_ingestion_enabled: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=True,
        description=(
            "Whether this process runs the worker that ingests files attached to vector stores and deletes the "
            "chunks of removed files and deleted stores. Work is claimed safely across processes, so every process "
            "may run it; turn it off where only some should."
        ),
    )
    vector_store_ingestion_concurrency: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=2,
        ge=1,
        le=32,
        description=(
            "How many files one process ingests at once, 2 unless set, or 8 in `otari worker`, which has no API to "
            "slow down. Removals run apart from these, up to two at once."
        ),
    )
    vector_store_ingestion_max_running_per_workspace: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=1,
        ge=0,
        le=1024,
        description=(
            "How many files of one workspace may be ingested at once, across every process sharing the database, "
            "before its other files wait behind other workspaces' waiting files. With no other workspace waiting, "
            "free workers still take its files. 0 takes files purely by age. The default, 1, is below the default "
            "concurrency of 2."
        ),
    )
    vector_store_ingestion_poll_interval_sec: Annotated[float, Shown(SettingsGroup.TOOLS)] = Field(
        default=2.0,
        ge=0.1,
        le=300,
        allow_inf_nan=False,
        description=(
            "How long a process with nothing to do waits before looking again for a queued file or a due removal. "
            "A first removal can wait this long. In a process that serves the API, a shorter wait doubles up to "
            "30 seconds while no file or removal is unfinished, and goes back to this once one is attached or removed "
            "through that process."
        ),
    )
    vector_store_ingestion_lease_sec: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=300,
        ge=60,
        le=86_400,
        description=(
            "How long a claimed file may go without its worker reporting before another worker takes it over, "
            "as after a crash. The worker reports every third of this, stamped with its own clock, so the clocks "
            "of every process sharing the database must agree to well within the other two thirds."
        ),
    )
    vector_store_ingestion_job_timeout_sec: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=1800,
        ge=60,
        le=86_400,
        description=(
            "The longest one attempt at ingesting a file may run. An attempt that runs over is stopped and "
            "retried later, as a failure that may pass would be."
        ),
    )
    vector_store_ingestion_max_attempts: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=5,
        ge=1,
        le=50,
        description=(
            "How many times a file is tried, with growing waits between tries, before it fails. A refusal that "
            "retrying cannot change, such as a budget, fails it at once."
        ),
    )
    vector_store_ingestion_kept_chunks_days: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=7,
        ge=1,
        le=365,
        description=(
            "How many days the chunks already embedded are kept for a file that failed on something that may pass, "
            "so that attaching it again can carry on after them. After that a worker deletes them; with ingestion off "
            "in every process, they stay."
        ),
    )
    vector_store_reindex_kept_index_days: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=7,
        ge=1,
        le=365,
        description=(
            "How many days a vector store's old index stays in its database after the store moved to another embedding "
            "model. After that a worker deletes it."
        ),
    )
    vector_store_ingestion_max_file_bytes: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=64 * 1024 * 1024,
        ge=1,
        # A file is read into memory whole.
        le=1024 * 1024 * 1024,
        description="The largest file a vector store ingests. A larger one fails as invalid_file.",
    )
    vector_store_ingestion_max_chunks_per_file: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=20_000,
        ge=1,
        # Above what the most text read from one file makes at the smallest chunk size.
        le=200_000,
        description=(
            "The most chunks one file may make, which bounds what one file can cost in embeddings. A file over it "
            "fails as invalid_file before anything is embedded."
        ),
    )
    vector_store_ingestion_embedding_batch: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=64,
        ge=1,
        le=2048,
        description=(
            "How many chunks go in one embedding call, each call billed and recorded as one embeddings request. A "
            "batch the model refuses as too long is sent again in parts, each its own call."
        ),
    )

    @field_validator("vector_store_database_url")
    @classmethod
    def _base_url_only(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value.strip().partition(":")[0].lower() in ("postgresql", "postgres"):
            try:
                PostgresAddress.split(value)
            except ValueError as exc:
                msg = f"vector_store_database_url is not accepted: {exc}"
                raise ValueError(msg) from None
            return value
        try:
            parts = urlsplit(value)
            parts.port  # noqa: B018 - reading it is the check: a port that is not a number in range raises
        except ValueError:
            msg = "vector_store_database_url must be a valid URL"
            raise ValueError(msg) from None
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            msg = "vector_store_database_url must be an http or https URL with a host"
            raise ValueError(msg)
        if "?" in value or "#" in value:
            msg = "vector_store_database_url must not have a query string or fragment"
            raise ValueError(msg)
        return value

    @field_validator("vector_store_database_provider")
    @classmethod
    def _known_provider(cls, value: str | None) -> str | None:
        if value is None:
            return None
        supported = AnyVector.get_supported_providers()
        if value not in supported:
            msg = f"vector_store_database_provider must be one of {', '.join(supported)}"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _url_fits_the_provider(self) -> Self:
        provider, url = self.vector_store_database_provider, self.vector_store_database_url
        if provider is None or not url:
            return self
        try:
            hosted = hosted_provider_at(url)
        except ValueError as exc:
            msg = f"vector_store_database_url is not accepted: {exc}"
            raise ValueError(msg) from None
        if hosted not in (None, provider):
            msg = f"vector_store_database_url is {hosted}'s own address: set vector_store_database_provider to {hosted}"
            raise ValueError(msg)
        wants_postgres = AnyVector.get_provider_metadata(provider).transport == "postgres"
        if wants_postgres != (not url.strip().lower().startswith("http")):
            kind = "a postgresql" if wants_postgres else "an http or https"
            msg = f"vector_store_database_url must be {kind} URL for vector_store_database_provider {provider}"
            raise ValueError(msg)
        if wants_postgres:
            _, password = PostgresAddress.split(url)
            if bool(password) == bool(self.vector_store_database_api_key):
                msg = (
                    f"vector_store_database_provider {provider} takes the database user's password once: in "
                    "vector_store_database_api_key, or in vector_store_database_url"
                )
                raise ValueError(msg)
        return self

    @field_validator("vector_store_database_region")
    @classmethod
    def _region_of_the_provider(cls, value: str | None, info: ValidationInfo) -> str | None:
        provider = info.data.get("vector_store_database_provider")
        if value is None or provider is None:
            return value
        try:
            return AnyVector.get_provider_class(provider).check_region(value)
        except ValueError as exc:
            msg = f"vector_store_database_region was refused: {exc}"
            raise ValueError(msg) from None

    @model_validator(mode="after")
    def _hosted_database_over_tls(self) -> Self:
        provider, url = self.vector_store_database_provider, self.vector_store_database_url
        if provider is None or url is None or AnyVector.get_provider_metadata(provider).default_api_base is None:
            return self
        if urlsplit(url).scheme.lower() != "https":
            msg = f"vector_store_database_url must use https for {provider}, which takes its key on every call"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _hosted_database_is_named(self) -> Self:
        provider = self.vector_store_database_provider
        if (
            provider is not None
            and self.vector_store_database_name is None
            and AnyVector.get_provider_metadata(provider).default_api_base is not None
        ):
            msg = (
                f"vector_store_database_name is required for {provider}, where every account has the same address: "
                "name the account, and change the name whenever you change to a key of another one"
            )
            raise ValueError(msg)
        return self

    def prepare_worker(self) -> None:
        """Take the settings of a process that only ingests. An API instance is the one that changes the schema."""
        if not self.vector_store_ingestion_enabled:
            msg = (
                "vector_store_ingestion_enabled is false, so this worker would have nothing to do. Set "
                "OTARI_VECTOR_STORE_INGESTION_ENABLED=true for the worker, which overrides a config file it shares "
                "with API instances that do not ingest."
            )
            raise ValueError(msg)
        if "vector_store_ingestion_concurrency" not in self.model_fields_set:
            self.vector_store_ingestion_concurrency = WORKER_CONCURRENCY
