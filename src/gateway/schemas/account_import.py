"""Requests and responses of an account import: the plan of what moves, and what applying it did.

Money is a decimal string ("50.00"), never a float, and a pasted credential is a
``SecretStr`` so neither validation nor a repr echoes it.
"""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, SecretStr

ImportItemStatus = Literal["moves_as_is", "moves_with_change", "needs_you", "stays_behind"]
ImportItemKind = Literal["key", "budget", "provider_key", "workspace", "setting"]
SourceTokenKind = Literal["regular", "management"]
SourceTokenScope = Literal["key", "organization", "workspace"]
LimitReset = Literal["daily", "weekly", "monthly"]
CoverageEntity = Literal["keys", "provider_keys", "workspaces", "credits", "presets", "guardrails", "members"]
NotReadReason = Literal["needs_management_key", "workspace_scoped_key", "forbidden", "truncated", "not_supported_yet"]
StaysBehindTopic = Literal["presets", "guardrails", "members", "credits", "usage_history"]
ProviderKeyFit = Literal["pasteable", "needs_settings", "unsupported"]
FallbackKeySource = Literal["pasted", "dedicated"]
ItemOutcome = Literal["created", "already_imported", "skipped", "failed"]
FallbackOutcome = Literal["created", "already_configured", "not_requested", "failed"]
ImportRunOutcome = Literal["applied", "partially_applied"]
ModelChange = Literal[
    "none", "variant_dropped", "free_to_paid", "latest_alias", "router_unsupported", "preset_unsupported"
]
RemainingReason = Literal["secret_not_provided", "needs_settings", "failed"]
DroppedRestriction = Literal["api_keys", "users", "workspace"]

# The most one plan holds, so every row a plan can offer fits one apply: a key and its budget per key.
MAX_PLAN_KEYS = 2_000
MAX_PLAN_PROVIDER_KEYS = 500
MAX_PLAN_WORKSPACES = 50
MAX_SELECTED_ITEMS = 2 * MAX_PLAN_KEYS + MAX_PLAN_PROVIDER_KEYS


def _printable_ascii(token: SecretStr) -> SecretStr:
    """Refuse a key no HTTP header can carry, such as a paste with a smart quote, before it is sent anywhere."""
    value = token.get_secret_value()
    if not (value.isascii() and value.isprintable()):
        raise ValueError("must be printable ASCII")
    return token


SourceToken = Annotated[
    SecretStr,
    # A paste often carries a newline or a space around the key, which is not part of it.
    BeforeValidator(lambda value: value.strip() if isinstance(value, str) else value),
    Field(min_length=10, max_length=512),
    AfterValidator(_printable_ascii),
]
ProviderSecret = Annotated[SecretStr, Field(min_length=1, max_length=4096)]
UsdAmount = Annotated[str, Field(description="A US dollar amount as a decimal string, such as 50.00.")]


class OpenRouterPlanRequest(BaseModel):
    """Read an OpenRouter account with a key pasted for this request only. The key is never stored."""

    model_config = ConfigDict(extra="forbid")

    token: SourceToken = Field(description="An OpenRouter API key, or a read-only management key.")
    workspace_id: uuid.UUID = Field(description="The Otari workspace the imported keys land in.")


class ImportTokenInfo(BaseModel):
    """What the pasted key is, by OpenRouter's masked label; never the secret."""

    kind: SourceTokenKind
    scope: SourceTokenScope
    label: str


class CoverageRead(BaseModel):
    """One kind of thing the import read, and how many; ``workspace`` is null for a read of the whole account."""

    entity: CoverageEntity
    count: int
    workspace: str | None = None


class CoverageNotRead(BaseModel):
    """One kind of thing the import could not read, and why."""

    entity: CoverageEntity
    reason: NotReadReason
    limit: int | None = Field(
        default=None,
        description=(
            "With reason truncated, how many the read stops at: only the first that many were read, and a later "
            "read starts from the same first ones."
        ),
    )


class ImportCoverage(BaseModel):
    """What the import read and what it could not."""

    read: list[CoverageRead]
    not_read: list[CoverageNotRead]


class PlanKey(BaseModel):
    """The Otari key an OpenRouter key becomes."""

    name: str
    label: str | None = None
    expires_at: datetime | None = None
    expiry_clamped: bool = Field(
        default=False, description="True when the deployment's longest key lifetime shortened the expiry."
    )
    expired: bool = Field(default=False, description="True when the key had expired at the source, so it stays behind.")


class PlanBudget(BaseModel):
    """The spending limit an OpenRouter key carried, as the Otari key's own budget."""

    key_item_id: str
    limit_usd: UsdAmount
    reset: LimitReset | None = Field(description="How often the limit resets; null is a lifetime cap.")
    used_usd: UsdAmount | None = Field(default=None, description="OpenRouter's usage in the current period.")
    includes_byok: bool = False


class ModelTranslation(BaseModel):
    """How an OpenRouter model id reads in Otari."""

    before: str
    after: str
    change: ModelChange


class PlanProviderKey(BaseModel):
    """A provider key brought to OpenRouter, which the admin pastes again to move."""

    source_provider: str
    provider: str | None = Field(description="The Otari provider it becomes, or null when Otari has none.")
    fit: ProviderKeyFit
    name: str
    label: str | None = None
    allowed_models: list[ModelTranslation] = Field(
        default_factory=list,
        description="The models the credential was limited to; the stored key offers only those it can match.",
    )
    restrictions_dropped: list[DroppedRestriction] = Field(
        default_factory=list,
        description=(
            "Limits the source held that an organization provider key cannot: to some API keys, to some members, "
            "or to one of several workspaces. The stored key serves every key and workspace of the organization."
        ),
    )


class PlanWorkspace(BaseModel):
    """An OpenRouter workspace, and the Otari workspace its keys land in."""

    name: str
    key_count: int


class PlanSetting(BaseModel):
    """Something that stays at OpenRouter."""

    topic: StaysBehindTopic
    credits_usd: UsdAmount | None = None


class ImportPlanItem(BaseModel):
    """One row of the plan. Exactly one of the kind objects is set, the one ``kind`` names."""

    id: str = Field(description="Stable across plans: '<kind>:<source id>'.")
    kind: ImportItemKind
    status: ImportItemStatus
    title: str
    source_workspace: str | None = None
    selectable: bool
    default_selected: bool
    depends_on: list[str] = Field(default_factory=list)
    already_imported: bool = False
    existing_target_id: str | None = None
    key: PlanKey | None = None
    budget: PlanBudget | None = None
    provider_key: PlanProviderKey | None = None
    workspace: PlanWorkspace | None = None
    setting: PlanSetting | None = None


class PastedKeyFacts(BaseModel):
    """The pasted key, as the fallback would use it."""

    label: str
    limit_usd: UsdAmount | None = None
    reset: LimitReset | None = None


class FallbackDecision(BaseModel):
    """Whether to route unmatched models through OpenRouter, and what the organization already has."""

    already_configured: bool
    pasted_key_usable: bool = Field(description="False for a management key, which cannot make completion calls.")
    pasted_key: PastedKeyFacts | None = None
    connected_providers: list[str] = Field(
        default_factory=list,
        description=(
            "Providers the organization already calls with its own key in every workspace, OpenRouter excluded, "
            "by provider id."
        ),
    )


class ReachableModel(BaseModel):
    """A model a call reaches, the provider it takes there, and whether that route has a price."""

    model: str = Field(description="Spelled the way the application sends it, such as openai/gpt-4o-mini.")
    provider: str = Field(description="The provider the call takes, by provider id, such as openai.")
    priced: bool


class ImportPlan(BaseModel):
    """What an import would do. Stored for 30 minutes, without any secret, for ``apply`` to act on."""

    plan_id: uuid.UUID
    expires_at: datetime
    workspace_id: uuid.UUID
    token: ImportTokenInfo
    coverage: ImportCoverage
    items: list[ImportPlanItem]
    fallback: FallbackDecision
    reachable_now: ReachableModel | None = Field(
        default=None,
        description=(
            "The model a test call would use with what the organization reaches before the import, "
            "or null when it reaches none."
        ),
    )
    pricing_required: bool = Field(default=False, description="Whether the deployment refuses a model nothing prices.")


class OpenRouterKeyCheckRequest(BaseModel):
    """Check an OpenRouter key before using it for the fallback. Nothing is stored."""

    model_config = ConfigDict(extra="forbid")

    token: SourceToken


class OpenRouterKeyCheck(BaseModel):
    """What an OpenRouter key is, and whether it can serve the fallback."""

    kind: SourceTokenKind
    label: str
    usable_for_fallback: bool
    limit_usd: UsdAmount | None = None
    reset: LimitReset | None = None


class FallbackRequest(BaseModel):
    """The fallback the admin chose. ``key_source`` and ``api_key`` are required when ``enabled``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    key_source: FallbackKeySource | None = None
    api_key: SourceToken | None = None


class OpenRouterApplyRequest(BaseModel):
    """Apply a stored plan: the rows to move, the provider keys pasted again, and the fallback."""

    model_config = ConfigDict(extra="forbid")

    plan_id: uuid.UUID
    selected_item_ids: list[Annotated[str, Field(max_length=256)]] = Field(
        default_factory=list, max_length=MAX_SELECTED_ITEMS
    )
    provider_key_secrets: dict[Annotated[str, Field(max_length=256)], ProviderSecret] = Field(
        default_factory=dict, max_length=MAX_PLAN_PROVIDER_KEYS
    )
    fallback: FallbackRequest = Field(default_factory=FallbackRequest)
    acknowledged_restrictions: list[Annotated[str, Field(max_length=256)]] = Field(
        default_factory=list,
        max_length=MAX_PLAN_PROVIDER_KEYS,
        description=(
            "Provider key rows whose dropped restrictions the admin accepted. A pasted secret for a row with "
            "restrictions_dropped is refused unless its id is here."
        ),
    )


class CreatedImportedKey(BaseModel):
    """A key the import created. ``secret`` is returned here once and never again."""

    item_id: str
    key_id: str
    name: str
    secret: str
    key_prefix: str | None = Field(default=None, description="The key's display fingerprint, as the key list shows it.")
    key_suffix: str | None = Field(default=None, description="The key's last characters, as the key list shows them.")
    replaces_label: str | None = None
    workspace_id: uuid.UUID
    budget_id: str | None = None


class ImportItemResult(BaseModel):
    """What applying one row did. ``message`` is safe to show, and null on success."""

    item_id: str
    kind: ImportItemKind
    outcome: ItemOutcome
    target_id: str | None = None
    message: str | None = None


class FallbackResult(BaseModel):
    """What applying the fallback did."""

    outcome: FallbackOutcome
    provider_key_id: str | None = None
    label: str | None = None
    message: str | None = None


class ImportTestCall(BaseModel):
    """A key for a test call and a model it can reach; ``model`` is null when none is known."""

    key_item_id: str | None = Field(
        default=None,
        description="The plan row of the key: the first one this apply created, or with existing_key an earlier one.",
    )
    existing_key: bool = Field(
        default=False,
        description=(
            "Whether key_item_id names a key an earlier import of this account created in the plan's workspace, "
            "still active, because this apply created none. Its secret is not in this response."
        ),
    )
    model: str | None = Field(
        default=None, description="Spelled the way the application sends it, such as openai/gpt-4o-mini."
    )
    priced: bool = Field(default=False, description="Whether the route the model takes has a price.")
    pricing_required: bool = Field(default=False, description="Whether the deployment refuses a model nothing prices.")
    provider: str | None = Field(
        default=None, description="The provider the model is expected to take, by provider id, such as openrouter."
    )
    offering: str | None = Field(
        default=None, description="The offering the model is expected to take, such as openai:gpt-4o-mini."
    )
    only_route: bool = Field(
        default=False,
        description=(
            "Whether provider is the only route the model has from the key's workspace, so a provider's refusal "
            "of the test call came from it rather than from another route a fallback tried."
        ),
    )


class RemainingItem(BaseModel):
    """A row that still needs the admin after the import."""

    item_id: str
    kind: ImportItemKind
    title: str
    reason: RemainingReason


class ImportResult(BaseModel):
    """What applying a plan did."""

    run_id: uuid.UUID
    status: ImportRunOutcome
    created_keys: list[CreatedImportedKey]
    results: list[ImportItemResult]
    fallback: FallbackResult
    test: ImportTestCall
    remaining: list[RemainingItem]
