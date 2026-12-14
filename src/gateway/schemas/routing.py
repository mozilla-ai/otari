"""Request and response models of the routing domain."""

import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from gateway.core.config import MAX_AGENT_MODEL_CANDIDATES

Harness = Literal["claude-code", "pi"]
"""The agent harnesses Otari recommends a subagent's model for."""

OtariModelId = Annotated[str, StringConstraints(max_length=256, pattern=r"^(?:[^:/\s]+[:/]\S+|[^:/\s]+)$")]
"""A model as a request names it: a catalog id, ``<vendor>/<model>``, a bare catalog slug, or a pinned
``<provider>:<model>``."""


class AgentModelRecommendationRequest(BaseModel):
    """A coding agent about to start a subagent, asking which model it should run on.

    Every field but ``user`` is a fact the harness already holds at spawn time.
    The prompt is the task the subagent is given; it is read for the
    recommendation and never stored or logged.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "harness": "claude-code",
                "session_id": "bf05abe2-5ff2-4eb0-8459-ab578d5c9468",
                "tool_use_id": "toolu_01Ab3dEfGh",
                "agent_type": "Explore",
                "description": "Find the budget reservation code",
                "prompt": "Find where budgets are reserved before dispatch and report the call chain.",
                "parent_model": "claude-opus-5",
                "requested_model": None,
            }
        },
    )

    harness: Harness = Field(
        description=(
            "The agent harness asking. It decides the candidates: `agent_recommender_candidates`, Claude Code's "
            "own aliases, for `claude-code`, and the request's own `candidates` for `pi`."
        )
    )
    candidates: dict[OtariModelId, Annotated[str, StringConstraints(max_length=1024)] | None] | None = Field(
        default=None,
        min_length=2,
        max_length=MAX_AGENT_MODEL_CANDIDATES,
        description=(
            "The models the subagent may be sent to, each named as a request names it (a catalog id, "
            "`<vendor>/<model>`, a bare name the catalog resolves, or a pinned `<provider>:<model>`), with what it "
            "is for (or null when the name says enough). A bare name is taken only where the caller's catalog "
            "resolves it as it would a request's model. Required for `pi`, refused for `claude-code`."
        ),
    )
    session_id: str = Field(
        min_length=1, max_length=256, description="The harness's own id for the session the spawn happens in."
    )
    tool_use_id: str = Field(
        min_length=1, max_length=256, description="The harness's own id for the tool call that spawns the subagent."
    )
    agent_type: str = Field(
        min_length=1,
        max_length=128,
        description="The subagent type: a built-in such as `Explore` or `Plan`, or a custom agent's name.",
    )
    description: str = Field(default="", max_length=1024, description="The caller's short description of the task.")
    prompt: str = Field(min_length=1, max_length=65_536, description="The task the subagent is given.")
    parent_model: str = Field(
        min_length=1, max_length=256, description="The model the parent conversation runs on, as the harness names it."
    )
    requested_model: str | None = Field(
        default=None,
        max_length=256,
        description="The model the caller asked for, if any. Sent as a fact; the recommendation is the gateway's.",
    )
    user: str | None = Field(
        default=None,
        description="User ID the decision is billed to when asking with the master key; not sent upstream.",
    )


class AgentModelRecommendation(BaseModel):
    """The model recommended for the subagent."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "model": "sonnet",
                "reason": "sonnet with 72%",
                "probabilities": {"haiku": 0.21, "sonnet": 0.72, "opus": 0.07},
                "decision_id": "0b0e8a52-6d0e-4c0f-9a57-0c7f6a4f3a11",
            }
        }
    )

    model: str = Field(description="A model alias or id the harness can start the subagent on.")
    reason: str | None = Field(default=None, description="Why, in one short sentence the harness may show.")
    probabilities: dict[str, float] | None = Field(
        default=None, description="The decision model's probability for each candidate, when it reports them."
    )
    decision_id: uuid.UUID | None = Field(
        default=None,
        description="The gateway's record of this recommendation. Absent where the record could not be kept.",
    )


TokenCount = Annotated[int, Field(ge=0, le=10**10)]


class SubagentUsageLine(BaseModel):
    """What a subagent consumed on one model, as its harness counted it.

    The cache counts are beside `input_tokens`, not inside it.
    """

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1, max_length=256, description="The model, as the harness names it.")
    input_tokens: TokenCount = Field(description="Input tokens that were neither read from nor written to a cache.")
    output_tokens: TokenCount
    cache_read_tokens: TokenCount = 0
    cache_write_tokens: TokenCount = 0


class SubagentOutcomeReport(BaseModel):
    """What the subagent a recommendation started has consumed so far, in total.

    Each report replaces the one before it, so a harness sends running totals
    and may send them more than once.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "usage": [
                    {
                        "model": "claude-haiku-5-5",
                        "input_tokens": 1200,
                        "output_tokens": 800,
                        "cache_read_tokens": 42000,
                        "cache_write_tokens": 9000,
                    }
                ]
            }
        },
    )

    usage: list[SubagentUsageLine] = Field(
        min_length=1, max_length=16, description="One line per model the subagent ran on."
    )


class SavingsAmounts(BaseModel):
    """What a group of subagent decisions comes to, in USD.

    The two costs sum only the decisions whose outcome is priced on both
    sides, which `measured` and `estimated` count. `router_cost` sums every
    decision in the group, so `net_saved` can be negative.
    """

    decisions: int = Field(description="Recommendations answered.")
    with_outcome: int = Field(description="Decisions whose subagent's consumption was reported.")
    measured: int = Field(description="Priced outcomes read from metered usage.")
    estimated: int = Field(description="Priced outcomes read from the harness's own token counts.")
    baseline_cost: float = Field(description="The subagents' tokens priced at the models they would have started on.")
    actual_cost: float = Field(description="The same tokens priced at the models they ran on.")
    router_cost: float = Field(description="What the recommendations themselves were charged.")
    gross_saved: float = Field(description="`baseline_cost` less `actual_cost`.")
    net_saved: float = Field(description="`gross_saved` less `router_cost`.")


class SubagentSavingsTotals(SavingsAmounts):
    """The whole window."""

    no_outcome: int = Field(description="Decisions with no consumption reported. Their router cost still counts.")
    unpriced: int = Field(description="Reported outcomes left out of the costs because a side has no price.")
    router_unanswered: int = Field(description="Recommendation requests the router failed to answer.")


class SubagentSavingsPoint(SavingsAmounts):
    """One time bucket, by when the recommendation was made."""

    bucket_start: str = Field(description="Canonical ISO-8601 UTC.")


class SavingsByAgentType(SavingsAmounts):
    """One subagent type."""

    agent_type: str


class SavingsBySwap(SavingsAmounts):
    """Reported outcomes with one baseline model and one model run on."""

    baseline_model: str = Field(
        description="The priced model the baseline was read as, or the harness's name for it where it was read as none."
    )
    ran_on: str = Field(description="The model the subagent ran on, as the harness named it.")


class SubagentSavingsPublic(BaseModel):
    """What the subagent router saved in a window, within the caller's scope."""

    recommender_available: bool = Field(description="Whether anything answers a recommendation on this deployment.")
    totals: SubagentSavingsTotals
    measured: SavingsAmounts = Field(description="The decisions whose outcome is metered.")
    estimated: SavingsAmounts = Field(description="The decisions whose outcome is the harness's own count.")
    series: list[SubagentSavingsPoint]
    by_agent_type: list[SavingsByAgentType] = Field(description="Largest saving first, at most 20.")
    by_swap: list[SavingsBySwap] = Field(description="Largest saving first, at most 20.")


class RecommendationRefusal(BaseModel):
    """The body of a recommendation request the gateway refuses."""

    detail: str = Field(description="Why the request was refused.")


class FallbackOfferingPublic(BaseModel):
    """One offering a catalog ID tries, and who runs the built-in tools on it."""

    model_config = ConfigDict(from_attributes=True)

    selector: str = Field(description="The offering, in `instance:model` form.")
    provider: str = Field(description="The provider instance the selector names.")
    provider_type: str = Field(description="The any-llm implementation behind the instance.")
    input_price: float | None = Field(
        description="USD per million input tokens at the organization's rates, the price the order ranks by. "
        "Null where the offering is unpriced."
    )
    own_tools: list[str] = Field(
        description=(
            "Built-in tools this provider runs itself, for a caller that declares them in the provider's own words "
            "and leaves the choice of executor to the deployment."
        )
    )
    otari_tools: list[str] = Field(description="Built-in tools Otari runs in this provider's place, for that caller.")


class PinnedTrafficPublic(BaseModel):
    """The requests one API key sent naming a provider or a policy rather than the catalog ID, by provider reached."""

    model_config = ConfigDict(from_attributes=True)

    api_key_id: str | None = Field(
        description="The key, or null for requests made without one or whose key was deleted."
    )
    key_name: str | None = Field(description="The key's name, or null where it has none.")
    provider: str = Field(description="The provider instance the requests reached.")
    requests: int


class AutomaticFallbackPublic(BaseModel):
    """One model the caller's organization used in the window, and the fallback a catalog ID gives it."""

    model_config = ConfigDict(from_attributes=True)

    id: str = Field(description="The catalog ID a caller sends to get the fallback, e.g. `anthropic/claude-sonnet-5`.")
    name: str
    offerings: list[FallbackOfferingPublic] = Field(
        description=(
            "Offerings in baseline catalog order. Automatic selection can reorder them per request "
            "using cost, recent health, load, region, latency and cache continuity. One entry means no backup."
        )
    )
    requests: int = Field(description="Requests served in the window, each counted once however many attempts.")
    fell_back: int = Field(description="Of `requests`, the successful ones a later offering served.")
    pinned: int = Field(
        description="Of `requests`, those that named an offering or a policy rather than the catalog ID, "
        "and so got no automatic fallback."
    )
    pinned_provider: str | None = Field(description="The instance most pinned requests reached.")
    pinned_keys: list[PinnedTrafficPublic] = Field(
        description="`pinned` by API key and the provider that served it, most first. "
        "Includes requests that named a policy, which may have fallen back within it."
    )


class AutomaticFallbacksResponse(BaseModel):
    """The automatic fallbacks the caller's organization used."""

    window_days: int = Field(description="How many days of traffic the counts cover.")
    models: list[AutomaticFallbackPublic] = Field(description="Most requested first.")


ModelAccess = Literal["direct", "policy_only"]
"""``direct``: any caller allowed the model may call it. ``policy_only``: only the policies granted it may."""


class PolicyModelAccessPublic(BaseModel):
    """How one candidate of a routing policy may be reached in its workspace."""

    model_config = ConfigDict(from_attributes=True)

    selector: str = Field(
        description=(
            "The candidate as the policy declares it. A reserved offering granted to this policy that is no "
            "longer one of its candidates is listed after them, in `instance:model` form, so it can be released."
        )
    )
    access: ModelAccess = Field(
        description=(
            "`policy_only` when the workspace reserves the offering or its hosted parent for the policies in "
            "`allowed_policies`. Direct selectors and ordinary aliases cannot call a reserved offering. "
            "`direct` otherwise."
        )
    )
    allowed_policies: list[str] = Field(
        description=(
            "Workspace-wide policies, by current name, that may reach the offering. Empty for `direct`, and "
            "for a reserved offering no remaining policy may reach."
        )
    )
    canonical_selector: str | None = Field(
        default=None, description="The resolved offering, shared by equivalent candidate spellings."
    )
    inherited_from: str | None = Field(
        default=None, description="The hosted provider's parent selector whose reservation also applies to this region."
    )


class PolicyModelAccessResponse(BaseModel):
    """The model access of each candidate of one routing policy."""

    models: list[PolicyModelAccessPublic] = Field(
        description="The policy's candidates in plan order, then reservations granted to it that it no longer declares."
    )


class PolicyModelAccessChangeRequest(BaseModel):
    """Set one candidate of the policy to ``access``."""

    model_config = ConfigDict(extra="forbid")

    selector: str = Field(
        min_length=1,
        max_length=512,
        description=(
            "A candidate of the policy, as written in it or as its resolved `instance:model`, or, to release "
            "it, a reservation granted to the policy that it no longer declares."
        ),
    )
    access: ModelAccess = Field(
        description=(
            "`policy_only` reserves the offering and grants this policy, keeping other policies' grants. "
            "`direct` removes the reservation, and every policy's grant with it. Only `direct` applies to a "
            "reservation the policy no longer declares."
        )
    )


class PolicyModelAccessRequest(BaseModel):
    """Changes to a policy's model access, applied together or not at all."""

    model_config = ConfigDict(extra="forbid")

    models: list[PolicyModelAccessChangeRequest] = Field(
        max_length=64,
        description="Candidates to change, each once. A candidate left out keeps its access.",
    )


# Subagent routers: the stored decision models that recommend a subagent's model
#
# No shape here carries key material: a stored key is known by whether there is
# one and its last four characters, which a key of four or fewer goes without.
# Prices are USD per million of the decision model's tokens, as floats, the way
# every other rate on the wire is; the store keeps them exact.

Rate = Annotated[float, Field(ge=0, le=1_000_000)]
"""USD per million tokens. The ceiling keeps a typo inside the stored column."""


class AgentRecommenderCreate(BaseModel):
    """Add a subagent router. The first one added is switched on; a later one waits to be."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(
        min_length=1, max_length=32, description="The decision provider: typesafe, openrouter, gemini or llamacpp."
    )
    model: str = Field(min_length=1, max_length=255, description="The decision model, as the provider names it.")
    api_base: str | None = Field(
        default=None, max_length=1024, description="Root URL of the provider; blank for its own."
    )
    api_key: str | None = Field(
        default=None, min_length=1, max_length=1024, description="Stored encrypted, never returned."
    )
    input_price_per_million: Rate = 0.0
    output_price_per_million: Rate = 0.0


class AgentRecommenderUpdate(BaseModel):
    """Change a subagent router. An omitted field keeps its stored value.

    Omitting ``api_key`` keeps the stored key while the provider and the API
    base stay the same, so a price change never has to re-send a secret. A new
    provider or address needs its own key, unless it is a self-hosted server
    that takes none. A blank ``api_base`` goes back to the provider's own
    address. Switching one on switches every other one off.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str | None = Field(default=None, min_length=1, max_length=32)
    model: str | None = Field(default=None, min_length=1, max_length=255)
    api_base: str | None = Field(default=None, max_length=1024)
    api_key: str | None = Field(default=None, min_length=1, max_length=1024)
    input_price_per_million: Rate | None = None
    output_price_per_million: Rate | None = None
    enabled: bool | None = None


class AgentRecommenderPublic(BaseModel):
    """One stored subagent router, known by its provider, model and the tail of its key."""

    id: uuid.UUID
    provider: str
    model: str
    api_base: str | None
    api_key_last4: str | None
    has_api_key: bool
    input_price_per_million: float
    output_price_per_million: float
    enabled: bool
    created_at: datetime
    updated_at: datetime | None


class AgentRecommendersPublic(BaseModel):
    """Every stored subagent router, oldest first."""

    data: list[AgentRecommenderPublic]
