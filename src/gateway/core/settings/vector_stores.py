"""Settings for vector stores: the vector database an operator configures for every workspace without its own."""

from typing import Annotated

from pydantic import BaseModel, Field, field_validator

from any_vector import AnyVector
from gateway.core.settings_view import OMITTED, SECRET, SettingsGroup, Shown


class VectorStoreSettings(BaseModel):
    vector_store_database_provider: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "The any-vector provider of the vector database this deployment's vector stores use when a workspace "
            "has not connected its own, such as qdrant. Unset, a workspace must connect one."
        ),
    )
    vector_store_database_url: Annotated[str | None, OMITTED] = Field(
        default=None,
        description=(
            "The URL of that database. Set by the operator, so it may be a private address, unlike the URL a "
            "workspace connects, which must be public."
        ),
    )
    vector_store_database_api_key: Annotated[str | None, SECRET] = Field(
        default=None,
        description="The key of that database, if it takes one.",
    )
    vector_store_database_name: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        min_length=1,
        max_length=64,
        description=(
            "A stable name for that database, such as shared-qdrant. A store records the database it was made on "
            "by this name when it is set, so the URL's host, port or scheme can change while the name stays. "
            "Unset, a store records the URL itself, and changing it strands the stores made before. Set it before "
            "changing the URL."
        ),
    )
    vector_store_default_embedding_model: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "The embedding model a vector store is pinned to when neither the request nor its workspace's "
            "connection names one, as provider:model."
        ),
    )
    vector_store_default_embedding_dimension: Annotated[int | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        ge=1,
        description="The dimension of that model's vectors, which lets a new store create its collection at once.",
    )

    @field_validator("vector_store_database_url")
    @classmethod
    def _base_url_only(cls, value: str | None) -> str | None:
        if value is not None and ("?" in value or "#" in value):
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
