"""Request and response shapes for the caller's grouped model catalog."""

import uuid
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from gateway.core.settings.inference import data_locations
from gateway.models.pricing import PriceSource
from gateway.schemas.providers import MAX_FILTER_NAMES, filter_names
from gateway.types.model_type import ModelType
from gateway.types.price_unit import PriceUnit


class CatalogCapabilities(BaseModel):
    """What a model can do, as models.dev reports it. Any offering's yes is the model's."""

    reasoning: bool = False
    tool_call: bool = False
    structured_output: bool = False
    attachment: bool = False
    temperature: bool = False


class CatalogModelSummary(BaseModel):
    """One model, as the list shows it."""

    id: str = Field(
        description="The catalog id, vendor-qualified where the vendor is known: `z-ai/glm-5.3`, else the bare slug."
    )
    selector: str | None = Field(
        default=None,
        description=(
            "The id as a selector: send it as `model` and the best offering the caller can reach answers. "
            "Priced offerings come first, and among them the organization's own key, then the vendor's own "
            "provider, then the cheapest. "
            "Null until the gateway has indexed the catalog."
        ),
    )
    resolves_to: str | None = Field(default=None, description="The offering `selector` resolves to.")
    name: str
    vendor: str | None
    description: str | None = Field(default=None, description="models.dev's, from the offering that named the model.")
    family: str | None = None
    type: ModelType | None = Field(
        default=None,
        description=(
            "What kind of model it is: the kind most of its offerings give, from the provider's listing or "
            "models.dev. A tie goes to the vendor's own provider. Null where no offering gives one."
        ),
    )
    capabilities: CatalogCapabilities
    input_modalities: list[str]
    output_modalities: list[str]
    context_window: int | None = Field(default=None, description="The largest any offering serves.")
    max_output_tokens: int | None = Field(default=None, description="The largest any offering serves.")
    release_date: str | None = None
    knowledge_cutoff: str | None = None
    open_weights: bool = False
    deprecated: bool = Field(default=False, description="True only when every offering with metadata says so.")
    offering_count: int
    provider_count: int
    providers: list[str] = Field(description="The provider instances offering it, sorted.")
    zero_data_retention_providers: list[str] = Field(
        default_factory=list,
        description=(
            "The provider instances offering it that are declared to keep no prompt or completion data, sorted."
        ),
    )
    data_locations: list[str] = Field(
        default_factory=list,
        description=(
            "Where the hosted providers offering it keep request data, as the operator declares it: ISO 3166-1 "
            "alpha-2 country codes, `EU` or `GLOBAL`, distinct and sorted. One entry per place a provider may "
            "serve it from, so a provider with several regions gives several. Providers that declare nothing, and "
            "every `providers:` instance and organization key, add none."
        ),
    )
    selectors: list[str] = Field(description="Every offering's selector, so the list can be searched by one.")
    price_sources: list[PriceSource] = Field(
        description="Which price lists the priced offerings came from, distinct and sorted."
    )
    unpriced_count: int = Field(description="How many offerings carry no price for this caller.")
    discovered: bool = Field(description="Whether any offering was discovered from its provider.")
    price_unit: PriceUnit | None = Field(
        default=None,
        description=(
            "What the cheapest prices are per: the unit every priced offering is priced in. Null where no "
            "offering is priced, or where offerings are priced in different units, which leaves both null."
        ),
    )
    min_input_price_per_million: float | None = Field(
        default=None,
        description=(
            "The cheapest offering's, per million of `price_unit`, at the comparison context where one was asked for."
        ),
    )
    min_output_price_per_million: float | None = None


class CatalogCapability(StrEnum):
    TOOL_CALL = "tool_call"
    REASONING = "reasoning"
    STRUCTURED_OUTPUT = "structured_output"
    ATTACHMENT = "attachment"
    OPEN_WEIGHTS = "open_weights"


class CatalogQuery(BaseModel):
    """Filters narrow the caller's catalog before sorting, counting, and paging."""

    at_context: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Compare prices for a request of this many input tokens: each model's minimum is taken "
            "from the pricing tier that request would settle at. Omitted, the base rates compare."
        ),
    )
    search: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Case-insensitive words, each in a model's name, vendor, id, or a selector's last path segment; "
            "a pasted selector, or part of one with a colon or slash, matches too. "
            "Provider instances are the `provider` filter's."
        ),
    )
    workspace_id: uuid.UUID | None = Field(
        default=None,
        description=(
            "For a signed-in caller, list only what a request billed to this workspace may call, with its "
            "own disabled keys and model lists applied. A workspace the caller cannot see answers 404. "
            "Ignored for an API key, which already names its workspace."
        ),
    )
    provider_filters: Literal["apply", "hidden"] = Field(
        default="apply",
        description=(
            "With `workspace_id`, `hidden` lists instead only the models the workspace's provider and model maker "
            "filters hide: those no provider it allows serves. Their prices are every provider's."
        ),
    )
    skip: int = Field(default=0, ge=0, description="Number of matching models to skip.")
    limit: int = Field(default=100, ge=1, le=1000, description="Maximum number of models to return.")
    provider: list[str] = Field(default_factory=list, max_length=100, description="Match any named provider instance.")
    vendor: list[str] = Field(
        default_factory=list, max_length=100, description="Match any vendor; an empty value names unknown vendors."
    )
    input_modality: list[str] = Field(default_factory=list, max_length=100, description="Require every input modality.")
    output_modality: list[str] = Field(
        default_factory=list, max_length=100, description="Require every output modality."
    )
    capability: list[CatalogCapability] = Field(
        default_factory=list, max_length=100, description="Require every capability."
    )
    type: list[ModelType] = Field(
        default_factory=list, max_length=100, description="Match any kind; a model of unknown kind does not match."
    )
    min_context: int = Field(default=0, ge=0, description="Minimum context window; unknown windows do not match.")
    max_input: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "Maximum cheapest input price per million tokens; unpriced models, and models priced in another "
            "unit, do not match."
        ),
    )
    pricing: Literal["all", "custom", "default", "priced", "unpriced"] = "all"
    source: Literal["all", "discovered", "custom"] = "all"
    zero_data_retention: bool = Field(
        default=False,
        description="Only models at least one provider declared to keep no prompt or completion data offers.",
    )
    data_location: list[str] = Field(
        default_factory=list,
        max_length=100,
        description=(
            "Only models a hosted provider serves from one of these data locations: ISO 3166-1 alpha-2 country "
            "codes, `EU` or `GLOBAL`. Matched as a workspace's `allowed_data_locations` is, so `EU` also matches "
            "each EU member state and `GLOBAL` only `GLOBAL`. A model whose location is undeclared matches none."
        ),
    )
    released_within_days: int = Field(
        default=0,
        ge=0,
        le=36500,
        description="Release window ending today (UTC); zero disables it. Unknown and future releases do not match.",
    )
    sort: Literal["name", "released", "input", "output", "context", "providers"] = "name"
    direction: Literal["asc", "desc"] = "asc"
    include_facets: bool = Field(
        default=False,
        description="Include the filter choices drawn from the whole authorized catalog.",
    )

    @field_validator("data_location")
    @classmethod
    def _data_location(cls, value: list[str]) -> list[str]:
        return data_locations(value)


class CatalogVendorFacet(BaseModel):
    value: str = Field(description="The vendor's name; empty for models whose vendor is unknown.")
    vendor_slug: str | None = None


class CatalogFacets(BaseModel):
    """The filter rail's choices, from the caller's whole authorized catalog rather than one page."""

    total_count: int = Field(ge=0, description="Authorized models before any of the request's filters.")
    providers: list[str] = Field(description="Every provider instance offering an authorized model, sorted.")
    vendors: list[CatalogVendorFacet]
    types: list[ModelType] = Field(description="Every kind an authorized model has, sorted.")
    data_locations: list[str] = Field(
        default_factory=list,
        description="Every data location a hosted provider declares for an authorized model, as listed, sorted.",
    )


class CatalogPage(BaseModel):
    count: int
    models: list[CatalogModelSummary]
    facets: CatalogFacets | None = None


ModelInputModality = Literal["text", "image", "audio", "video", "pdf"]

_MAX_TOKENS = 2**31 - 1


class ModelMetadataOverrideRequest(BaseModel):
    """What to say about a model in place of its server and models.dev. A null field is not overridden."""

    context_window: int | None = Field(default=None, gt=0, le=_MAX_TOKENS)
    max_output_tokens: int | None = Field(default=None, gt=0, le=_MAX_TOKENS)
    tool_call: bool | None = Field(default=None, description="Whether the model calls tools: `tools`, `tool_choice`.")
    reasoning: bool | None = Field(default=None, description="Whether the model reasons: `reasoning`.")
    structured_output: bool | None = Field(
        default=None,
        description="Whether the model takes `response_format`. Never offered where Otari cannot send it.",
    )
    input_modalities: list[ModelInputModality] | None = Field(
        default=None, min_length=1, max_length=5, description="What the model reads; `text` unless it says otherwise."
    )


class ModelMetadataOverridePublic(ModelMetadataOverrideRequest):
    """An override as stored, under the selector it describes."""

    selector: str = Field(description="The `provider:model` the override describes.")


class CatalogProviderSummary(BaseModel):
    """One provider instance and its count of models visible to the caller."""

    name: str = Field(description="The instance name a selector starts with, such as `fireworks` or `openai-eu`.")
    provider: str = Field(description="The any-llm implementation behind the instance.")
    display_name: str = Field(
        description=(
            "models.dev's name for the implementation, with the instance name after it where the two differ; "
            "the instance name where models.dev does not know it."
        )
    )
    model_count: int = Field(description="Catalog models the caller may see that this instance offers.")
    terms_url: str | None = Field(default=None, description="The provider's terms of service; null where none is set.")
    privacy_url: str | None = Field(default=None, description="The provider's privacy policy; null where none is set.")


class CatalogProvidersResponse(BaseModel):
    count: int = Field(description="Providers the caller may see, before paging.")
    providers: list[CatalogProviderSummary] = Field(description="The requested page, sorted by display name.")


class CatalogProviderModel(BaseModel):
    """One catalog model as one provider instance offers it."""

    id: str = Field(description="The catalog id, the one `GET /catalog/models/{id}` takes.")
    name: str
    vendor: str | None
    price_unit: PriceUnit | None = Field(
        default=None,
        description="What the prices are per. Null where nothing on this instance prices the model.",
    )
    input_price: float | None = Field(
        default=None,
        description=(
            "This instance's input rate for the caller, in USD per million of `price_unit`, as the catalog's "
            "`min_input_price_per_million` is. The cheapest where the instance offers the model more than once."
        ),
    )
    output_price: float | None = Field(
        default=None, description="This instance's output rate for the caller, in the same unit as `input_price`."
    )
    context_length: int | None = Field(default=None, description="The largest context window this instance serves.")


class CatalogProviderDetail(CatalogProviderSummary):
    """One provider instance and a page of the models it offers the caller, sorted by name."""

    models: list[CatalogProviderModel] = Field(description="The requested page; `model_count` is the total.")


class CatalogCredential(StrEnum):
    """Whose key serves a catalog offering, which also says who may price it."""

    DEPLOYMENT = "deployment"
    ORGANIZATION = "organization"
    HOSTED = "hosted"


class ProviderFilterPreviewRequest(BaseModel):
    """Filters to try on an organization's catalog without saving them."""

    allowed_providers: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)
    blocked_providers: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)
    allowed_vendors: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)
    blocked_vendors: list[str] | None = Field(default=None, max_length=MAX_FILTER_NAMES)
    workspace_id: uuid.UUID | None = Field(
        default=None,
        description=(
            "Try the lists on this workspace, counting from what the organization's saved filters leave it. "
            "Omitted, they are tried on the organization."
        ),
    )

    @field_validator("allowed_providers", "blocked_providers", "allowed_vendors", "blocked_vendors")
    @classmethod
    def _names(cls, value: list[str] | None) -> list[str] | None:
        return filter_names(value)


class ProviderFilterSource(StrEnum):
    HOSTED = "hosted"
    OWN_KEY = "own_key"
    CONFIGURED = "configured"


class ProviderFilterOption(BaseModel):
    provider_type: str | None = Field(
        default=None, description="Provider type that also matches an organization key by slug."
    )
    name: str = Field(
        description=(
            "What a filter list stores: a hosted provider's name, or a key's slug. A key's provider type "
            "also matches it, so a list may hold one key or every key of a type."
        )
    )
    display_name: str
    sources: list[ProviderFilterSource] = Field(description="Who pays for it here, sorted.")
    model_count: int = Field(description="Catalog models it offers this organization, before any filter.")


class VendorFilterOption(BaseModel):
    name: str = Field(description="The maker as the catalog names it, which is what a maker list stores.")
    model_count: int


class ProviderFilterPreview(BaseModel):
    """What the organization could call with the filters sent, and every provider and maker they can name."""

    total_models: int = Field(description="Catalog models the organization reaches before any provider filter.")
    kept_models: int = Field(description="Of those, the ones at least one offering the filters admit serves.")
    providers: list[ProviderFilterOption]
    vendors: list[VendorFilterOption]
