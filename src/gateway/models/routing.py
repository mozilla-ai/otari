"""Schema for the ``routing:`` config block: named routing policies.

A policy is a named model callers put in the ``model`` field. It decides which
real model serves the request, in what order candidates are tried, and which
guardrails always run. A one-target policy is the same thing as an alias, which
is why ``aliases:`` remains supported as its shorthand.

Two axes, deliberately separate:

* ``select`` decides where the plan *starts*. Entries are evaluated in order and
  the first whose ``when`` matches wins; the ``default`` entry is the
  fallthrough. A ``router`` entry hands ordering to a router backend instead.
* ``on_failure`` is what gets tried *after* a provider failure, in order.

Collapsing them into one list would make "did this entry not apply, or did it
fail?" ambiguous, and that ambiguity would surface in every log line and every
support thread. The names say which axis is which, and ``default`` is explicit
rather than positional so a misordered policy is refused instead of silently
having dead rules.

Every model here sets ``extra="forbid"``. ``GatewayConfig`` itself is
``extra="ignore"`` (a pydantic-settings default that also swallows stray env
vars), so a typo'd key inside a policy would otherwise vanish and the policy
would quietly not do what it says.

Also holds the routing tables.
"""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base
from gateway.models.guardrails import DEFAULT_DIRECTIONS, GuardrailDirection, GuardrailMode, distinct_directions
from gateway.models.money import UsdCost, UsdRate

__all__ = [
    "AGENT_RECOMMENDER_ENABLED_INDEX",
    "DECISIONS_BACKEND",
    "MAX_CANDIDATES",
    "MAX_CRITERIA_CHARS",
    "MAX_DECISION_MODEL_CHARS",
    "WEIGHTED_BACKEND",
    "AgentRecommender",
    "PolicyGuardrail",
    "PolicySpec",
    "RoutingConfig",
    "RoutingPolicy",
    "SelectEntry",
    "Threshold",
    "WhenClause",
]

# Ceiling on the compiled candidate list. Named rather than left implicit, and
# enforced by refusing the policy rather than by truncating it: a silently
# shortened chain is a failover policy that does less than it says.
MAX_CANDIDATES = 5

# The two backend names this schema knows, because theirs are the only
# parameters that live in the policy document (`weights`, and `model` with
# `criteria`). Defined here rather than imported from
# ``services.routing.backends`` because that module imports this one; ``backends``
# re-exports them, so there is still a single spelling.
WEIGHTED_BACKEND = "weighted"
DECISIONS_BACKEND = "decisions"

# The most a policy's criteria may say. Bounded because the criteria is sent to
# the decision model on every session it has not already decided, and an
# operator pasting a document into it should be told rather than billed.
MAX_CRITERIA_CHARS = 4000

# A decision model is stored as a provider name (up to 32 characters, see
# ``AgentRecommenderCreate``) and a model name (up to 255), and a policy names
# both as one `<provider>:<model>` selector, so this bound holds the sum rather
# than the model half alone: a selector the Subagent router page accepts must be
# one a policy can name.
MAX_DECISION_MODEL_CHARS = 32 + 1 + 255

_COMPARATORS = ("gte", "gt", "lte", "lt")


class Threshold(BaseModel):
    """A single numeric comparison, e.g. ``{gte: 80}``."""

    model_config = ConfigDict(extra="forbid")

    gte: float | None = None
    gt: float | None = None
    lte: float | None = None
    lt: float | None = None

    @model_validator(mode="after")
    def _exactly_one_comparator(self) -> Threshold:
        set_comparators = [name for name in _COMPARATORS if getattr(self, name) is not None]
        if len(set_comparators) != 1:
            raise ValueError(
                f"a threshold needs exactly one of {', '.join(_COMPARATORS)}; got "
                f"{len(set_comparators)} ({', '.join(set_comparators) or 'none'})"
            )
        return self

    @property
    def comparator(self) -> str:
        for name in _COMPARATORS:
            if getattr(self, name) is not None:
                return name
        raise AssertionError("validated threshold always has one comparator")

    @property
    def value(self) -> float:
        return float(getattr(self, self.comparator))

    def matches(self, observed: float) -> bool:
        """Whether ``observed`` satisfies this comparison."""
        threshold = self.value
        if self.gte is not None:
            return observed >= threshold
        if self.gt is not None:
            return observed > threshold
        if self.lte is not None:
            return observed <= threshold
        return observed < threshold

    def describe(self) -> str:
        symbols = {"gte": ">=", "gt": ">", "lte": "<=", "lt": "<"}
        return f"{symbols[self.comparator]} {self.value:g}"


class WhenClause(BaseModel):
    """Conditions gating one ``select`` entry. All present conditions must match.

    A closed set on purpose: it is greppable, validatable at write time, and
    cannot grow into an expression language evaluated on the request path.
    """

    model_config = ConfigDict(extra="forbid")

    budget_used_pct: Threshold | None = Field(
        default=None,
        description=(
            "Percentage already committed (spend + reserved) of the tightest budget gating the request: "
            "the user's own, or a spend ceiling on the request's scopes that caps every provider. "
            "Undefined when none of them is finite; an undefined value never matches, so the default entry is used."
        ),
    )
    budget_remaining_usd: Threshold | None = Field(
        default=None,
        description="USD left under the tightest of those budgets. Undefined in the same cases as budget_used_pct.",
    )
    user_id: str | list[str] | None = Field(default=None, description="Match one user id, or any in a list.")
    key_id: str | list[str] | None = Field(default=None, description="Match one API key id, or any in a list.")

    @model_validator(mode="after")
    def _at_least_one_condition(self) -> WhenClause:
        if not self.conditions():
            raise ValueError(
                "a `when` clause needs at least one condition "
                "(budget_used_pct, budget_remaining_usd, user_id, key_id); "
                "omit `when` entirely for an unconditional entry, or use `default`"
            )
        return self

    @model_validator(mode="after")
    def _budget_thresholds_stay_under_the_cap(self) -> WhenClause:
        """Refuse a rule that can only fire once the budget gate has already said no.

        The budget is enforced before selection: ``reserve_budget`` rejects a
        request whose estimate would push ``spend + reserved`` past ``max_budget``.
        So a rule written at 100% or above can never take effect, and an operator
        writing one believes they have configured "keep serving on a cheaper model
        after the budget runs out" when they have configured nothing. Tiering down
        keeps a caller *under* a cap; it is not a way past one.

        Only the upward comparators are unreachable. ``{lt: 100}`` and
        ``{lte: 100}`` mean "any caller still under the cap", which every request
        that gets as far as selection satisfies, so refusing those would reject a
        rule that works.
        """
        used = self.budget_used_pct
        if used is not None and used.comparator in ("gte", "gt") and used.value >= 100:
            raise ValueError(
                f"budget_used_pct {used.describe()} can never match: the budget gate rejects a request "
                "before selection once the cap is reached, so this rule would never take effect. "
                "Tiering down keeps a caller under a budget; it cannot serve traffic past one. "
                "Use a threshold below 100 (e.g. {gte: 80})."
            )
        return self

    def conditions(self) -> list[str]:
        """Names of the conditions actually set, for the selection reason."""
        names = ("budget_used_pct", "budget_remaining_usd", "user_id", "key_id")
        return [name for name in names if getattr(self, name) is not None]


class SelectEntry(BaseModel):
    """One entry in ``select``: a conditional target, the default, or a router."""

    model_config = ConfigDict(extra="forbid")

    when: WhenClause | None = None
    target: str | None = Field(default=None, description="Selector to use when `when` matches.")
    default: str | None = Field(default=None, description="Fallthrough selector. Exactly one entry must set this.")
    router: str | None = Field(default=None, description="Router backend that supplies the candidate ordering.")
    candidates: list[str] | None = Field(
        default=None,
        description=(
            "Selectors the router may order, for a `router` entry. Required there and meaningless "
            "elsewhere. The policy's `default` target is appended as the last resort if it is not "
            "already listed, so a router that declines can never leave the plan empty."
        ),
    )
    weights: dict[str, float] | None = Field(
        default=None,
        description=(
            "Share of traffic per candidate, for a `router: weighted` entry. Any non-negative numbers: "
            "they are normalized, so {a: 70, b: 30} and {a: 7, b: 3} are the same 70/30 split. A "
            "candidate left out gets 0, which keeps it in the plan as a failover target while sending it "
            "no traffic; that is how a provider is drained without being deleted."
        ),
    )
    model: str | None = Field(
        default=None,
        max_length=MAX_DECISION_MODEL_CHARS,
        description=(
            "The decision model that does the choosing, for a `router: decisions` entry: `<provider>:<model>`, "
            "naming a decision model configured on the Subagent router page. Sent the policy's `criteria` "
            "and the request's task, once per session rather than once per request."
        ),
    )
    criteria: str | None = Field(
        default=None,
        max_length=MAX_CRITERIA_CHARS,
        description=(
            "What the routing must be, in plain words, for a `router: decisions` entry: the instruction the "
            "decision model follows when it picks one of `candidates` for a request. The policy's whole "
            "routing rule, in the operator's own terms, such as 'prefer the cheapest model that can finish "
            "this task; use the largest only for architecture or security work'."
        ),
    )

    @model_validator(mode="after")
    def _exactly_one_destination(self) -> SelectEntry:
        chosen = [name for name in ("target", "default", "router") if getattr(self, name) is not None]
        if len(chosen) != 1:
            raise ValueError(
                f"a select entry needs exactly one of target, default, router; got "
                f"{len(chosen)} ({', '.join(chosen) or 'none'})"
            )
        return self

    @model_validator(mode="after")
    def _conditions_belong_to_targets(self) -> SelectEntry:
        if self.when is not None and self.default is not None:
            raise ValueError("the `default` entry is the fallthrough and cannot carry a `when` clause")
        if self.when is not None and self.router is not None:
            raise ValueError(
                "a `router` entry cannot carry a `when` clause: the router supplies the whole ordering, "
                "so combining it with a condition has no defined meaning"
            )
        return self

    @model_validator(mode="after")
    def _candidates_belong_to_routers(self) -> SelectEntry:
        """``candidates`` is the router's pool, so it only means something there.

        Required rather than optional, and at least two entries: a router asked to
        order one model has no decision to make, and an operator who wrote that
        believes they configured routing. Refusing says so at write time instead of
        serving the default forever and looking like a broken router.
        """
        if self.router is None:
            if self.candidates is not None:
                raise ValueError(
                    "`candidates` only applies to a `router` entry: it is the pool the router orders. "
                    "A static entry names its one model in `target` or `default`."
                )
            return self
        if not self.candidates:
            raise ValueError(
                f"a `router` entry needs `candidates`: the pool router '{self.router}' orders. "
                "Without it there is nothing to route among."
            )
        if len(self.candidates) < 2:
            raise ValueError(
                "a `router` entry needs at least 2 `candidates`: ordering a single model is not a "
                "routing decision. Name the models the router may choose between, cheapest included."
            )
        seen: set[str] = set()
        for selector in self.candidates:
            if selector in seen:
                raise ValueError(f"'{selector}' is listed twice in `candidates`; each candidate appears once")
            seen.add(selector)
        return self

    @model_validator(mode="after")
    def _weights_belong_to_the_weighted_router(self) -> SelectEntry:
        """``weights`` is the weighted backend's parameter, so it means nothing elsewhere.

        Refused on any other entry rather than ignored: a weight map on another
        router's entry or a static target reads as a traffic split and would do nothing.

        Required on a weighted entry, with no "unweighted means even" shorthand.
        Omission of a *candidate* already means zero share (that is how a provider
        is drained), so an omitted map would have to mean the opposite of an
        omitted key. Writing the same number for each candidate says "even split"
        without that contradiction.
        """
        if self.router is None or self.router.strip().lower() != WEIGHTED_BACKEND:
            if self.weights is not None:
                raise ValueError(
                    f"`weights` only applies to a `router: {WEIGHTED_BACKEND}` entry: it is the traffic "
                    "split that backend draws from. No other entry reads it."
                )
            return self
        if not self.weights:
            raise ValueError(
                f"a `router: {WEIGHTED_BACKEND}` entry needs `weights`: the share of traffic each "
                "candidate takes. For an even split, give every candidate the same number "
                "(e.g. {a: 1, b: 1})."
            )
        for selector, weight in self.weights.items():
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"weight for '{selector}' must be a finite, non-negative number; got {weight}")
        if not any(weight > 0 for weight in self.weights.values()):
            raise ValueError(
                "every weight is 0, so this entry could never select anything and the policy would "
                "always serve its default target. Give at least one candidate a positive weight."
            )
        return self

    @model_validator(mode="after")
    def _decision_fields_belong_to_the_decisions_router(self) -> SelectEntry:
        """``model`` and ``criteria`` are what the decisions backend asks, so nothing else reads them.

        Required there and refused elsewhere, for the reason ``weights`` is: an
        entry carrying them on another backend reads as configured smart routing
        and would do nothing. A criteria that is only whitespace is refused too,
        because the decision model would be asked to follow an empty rule and the
        operator would have no way to tell that from a rule it ignored.
        """
        is_decisions = self.router is not None and self.router.strip().lower() == DECISIONS_BACKEND
        if not is_decisions:
            named = [name for name in ("model", "criteria") if getattr(self, name) is not None]
            if named:
                raise ValueError(
                    f"`{'` and `'.join(named)}` only applies to a `router: {DECISIONS_BACKEND}` entry: "
                    "it is what that backend is asked. No other entry reads it."
                )
            return self
        model = (self.model or "").strip()
        if not model:
            raise ValueError(
                f"a `router: {DECISIONS_BACKEND}` entry needs `model`: the decision model that does the "
                "choosing, as `<provider>:<model>`. Without one there is nothing to ask."
            )
        provider, separator, bare = model.partition(":")
        if not separator or not provider.strip() or not bare.strip():
            raise ValueError(
                f"`model` is '{model}', which names no decision model. Write it as `<provider>:<model>`, "
                "as the decisions endpoint takes it (for example 'typesafe:jev-latest')."
            )
        if not (self.criteria or "").strip():
            raise ValueError(
                f"a `router: {DECISIONS_BACKEND}` entry needs `criteria`: what the routing must be, in "
                "plain words. A decision model asked to choose with no rule chooses arbitrarily."
            )
        return self

    @property
    def selector(self) -> str | None:
        """The static selector this entry resolves to, if it is not a router."""
        return self.target if self.target is not None else self.default


class PolicyGuardrail(BaseModel):
    """A guardrail the operator mandates for every request through the policy.

    The same entry a request or an organization mandate carries, so a policy's
    guardrail reads and acts exactly as theirs does.
    """

    model_config = ConfigDict(extra="forbid")

    profile: str = Field(min_length=1, max_length=128)
    mode: GuardrailMode = Field(
        description=(
            "Required, with no default: the request-level field defaults to 'monitor', so an omitted "
            "mode here would read as a mandate and behave as shadow mode."
        )
    )
    on: Annotated[list[GuardrailDirection], AfterValidator(distinct_directions)] = Field(
        default_factory=lambda: list(DEFAULT_DIRECTIONS),
        min_length=1,
        description="What the guardrail reads: input, tool_results, tool_calls, output. Defaults to input.",
    )
    on_unavailable: Literal["block", "monitor"] = Field(
        default="block",
        description=(
            "What to do when the guardrails service cannot be reached or gives no verdict. 'block' (the "
            "default) fails closed, which means a guardrails outage rejects every request through this "
            "policy, ahead of the fallback chain. 'monitor' serves the request and records that the check "
            "was skipped."
        ),
    )
    url: str | None = Field(
        default=None,
        min_length=1,
        description="Override the operator-set guardrails service URL. SSRF-checked like the request-level field.",
    )
    validate_kwargs: dict[str, Any] = Field(default_factory=dict)


class PolicySpec(BaseModel):
    """One named routing policy."""

    model_config = ConfigDict(extra="forbid")

    spec_version: Literal[1] = 1
    select: list[SelectEntry] = Field(min_length=1)
    on_failure: list[str] = Field(
        default_factory=list,
        description="Selectors to try, in order, after a provider failure on the selected candidate.",
    )
    guardrails: list[PolicyGuardrail] = Field(default_factory=list)
    # No `limits` yet, deliberately: streaming has no per-request first-chunk
    # deadline, so a per-policy override would validate, store, and do nothing.
    # It belongs here once streaming grows a deadline of its own.

    @model_validator(mode="after")
    def _one_default_and_it_comes_last(self) -> PolicySpec:
        default_positions = [index for index, entry in enumerate(self.select) if entry.default is not None]
        if len(default_positions) != 1:
            raise ValueError(
                f"select needs exactly one `default` entry (the fallthrough); found {len(default_positions)}"
            )
        if default_positions[0] != len(self.select) - 1:
            raise ValueError(
                "the `default` entry must come last in select: entries are evaluated in order, so any "
                "entry after the fallthrough could never be reached"
            )
        return self

    @model_validator(mode="after")
    def _candidate_count_within_cap(self) -> PolicySpec:
        # A router entry contributes its whole ordered pool at request time (the
        # walker cascades through it), so the cap counts the pool rather than one
        # head candidate. Without a router it is the selected candidate plus the
        # failure chain, as before.
        pool = self.router_candidates
        selected = len(pool) if pool else 1
        total = selected + len(self.on_failure)
        if total > MAX_CANDIDATES:
            detail = f"{selected} routed candidate(s) + on_failure" if pool else "1 selected + on_failure"
            raise ValueError(f"a policy may have at most {MAX_CANDIDATES} candidates ({detail}); this one has {total}")
        return self

    @model_validator(mode="after")
    def _weight_keys_name_candidates(self) -> PolicySpec:
        """Every weight has to name a model the router could actually pick.

        Checked here rather than on the entry because the pool includes the
        policy's ``default`` target, which lives outside the entry. Weighting the
        default is legitimate (that is how it takes a share of the traffic rather
        than only serving as the last resort), so the check has to see it.

        A typo'd key is refused instead of ignored: the split it describes would be
        nothing like the split that runs, and the weights that *are* recognized
        renormalize to fill the gap silently.
        """
        weights = self.router_weights
        if not weights:
            return self
        pool = self.router_candidates
        unknown = [selector for selector in weights if selector not in pool]
        if unknown:
            raise ValueError(
                f"weight key(s) {', '.join(repr(item) for item in unknown)} do not name a candidate of "
                f"this policy. Weights may name {', '.join(pool)} (the router's candidates plus the "
                "default target)."
            )
        return self

    @property
    def router_backend(self) -> str | None:
        """The router backend named by ``select``, if any."""
        for entry in self.select:
            if entry.router is not None:
                return entry.router
        return None

    @property
    def router_entry(self) -> SelectEntry | None:
        """The ``select`` entry that names a router, if any.

        The one entry a backend's parameters live on, so a caller that needs them
        (``model`` and ``criteria`` for decisions, ``weights`` for weighted) reads
        them from one place rather than repeating the search.
        """
        for entry in self.select:
            if entry.router is not None:
                return entry
        return None

    @property
    def router_weights(self) -> dict[str, float]:
        """The declared traffic split, empty for a policy that is not weighted.

        Kept as declared rather than normalized: normalizing needs the pool that
        survived this caller's allow-list, which is a request-time fact.
        """
        for entry in self.select:
            if entry.router is not None and entry.weights:
                return dict(entry.weights)
        return {}

    @property
    def router_candidates(self) -> list[str]:
        """The router's pool, with the default target guaranteed present as the tail.

        Empty for a policy with no router. The default target is appended rather
        than assumed: it is what serves when the router declines, so it has to be
        in the plan even if the operator left it out of ``candidates``.
        """
        for entry in self.select:
            if entry.router is not None and entry.candidates:
                pool = list(entry.candidates)
                if self.default_target not in pool:
                    pool.append(self.default_target)
                return pool
        return []

    @property
    def is_dynamic(self) -> bool:
        """Whether the selected candidate depends on request state.

        A dynamic policy has no single target, so it cannot be resolved on the
        surfaces that need one synchronously (pricing, the model catalog, the
        non-completion endpoints).
        """
        return self.router_backend is not None or any(entry.when is not None for entry in self.select)

    @property
    def default_target(self) -> str:
        """The fallthrough selector. Always present once validated."""
        for entry in self.select:
            if entry.default is not None:
                return entry.default
        raise AssertionError("validated spec always has exactly one default entry")

    def static_selectors(self) -> list[str]:
        """Every statically declared selector, in plan order, deduplicated.

        A router's ``candidates`` count as static: they are written in the policy,
        so they get the same startup and write-time checks (resolvable, not another
        policy or alias) as any other target. What the router decides at request
        time is only their *order*.
        """
        ordered: list[str] = []
        for entry in self.select:
            selector = entry.selector
            if selector is not None and selector not in ordered:
                ordered.append(selector)
            for candidate in entry.candidates or []:
                if candidate not in ordered:
                    ordered.append(candidate)
        for selector in self.on_failure:
            if selector not in ordered:
                ordered.append(selector)
        return ordered


class RoutingConfig(BaseModel):
    """The ``routing:`` block."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(
        default=True,
        description=(
            "Master switch. False makes the gateway behave as though no policy were configured, "
            "so a misrouting policy can be turned off without editing or deleting it."
        ),
    )
    policies: dict[str, PolicySpec] = Field(default_factory=dict)


class RoutingPolicy(Base):
    """A named routing policy, writable through the API.

    The runtime counterpart of the ``routing.policies`` block in config.yml. The
    spec is stored as JSON rather than as columns because it is a nested,
    versioned document (``select`` entries with conditions, ``on_failure``,
    guardrails); flattening it into columns would mean a migration per
    schema addition and would still need JSON for the conditions. It is validated
    against :class:`gateway.models.routing.PolicySpec` on write and again on load,
    so a row that predates a schema change surfaces as a startup warning rather
    than as a request-time crash.

    Scoping mirrors :class:`gateway.models.providers.ModelAlias` exactly,
    workspace included, and so does the two-constraint uniqueness (SQLite and
    PostgreSQL both treat NULLs as distinct in a unique index, so the composite
    constraint cannot keep one *workspace-wide* row per name). A policy and an alias are the same concept at
    different complexities, so it would be strange for their scoping rules to
    differ.
    """

    __tablename__ = "routing_policies"
    __table_args__ = (
        # Workspace-scoped for the same reason, and on the same precondition, as
        # :class:`gateway.models.providers.ModelAlias`: ``services/policy_store``
        # keys its cache by workspace, so two workspaces holding a "fast" policy
        # each resolve their own rather than one shadowing the other.
        UniqueConstraint("workspace_id", "name", "user_id", name="uq_routing_policies_workspace_name_user"),
        Index(
            "uq_routing_policies_workspace_global_name",
            "workspace_id",
            "name",
            unique=True,
            sqlite_where=text("user_id IS NULL"),
            postgresql_where=text("user_id IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column()
    spec: Mapped[dict[str, Any]] = mapped_column(JSON)
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    # The workspace this row belongs to; see `APIKey.workspace_id` for why.
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


# Unique over the rows switched on, so a second one cannot be. Named so the
# repository can tell this refusal from any other integrity error.
AGENT_RECOMMENDER_ENABLED_INDEX = "uq_agent_recommenders_enabled"


class AgentRecommender(Base):
    """A decision model that recommends a subagent's model, and what one recommendation costs.

    A deployment may hold several, and at most one is switched on. The key is
    stored encrypted (``secret_box``) and read back in one place, the
    recommender adapter, which hands it to the upstream inside this process.
    The two rates are what the caller is charged per million of the decision
    model's tokens; the most one call can cost is held before it and the
    tokens it used are charged after it.
    """

    __tablename__ = "agent_recommenders"
    __table_args__ = (
        Index(
            AGENT_RECOMMENDER_ENABLED_INDEX,
            "enabled",
            unique=True,
            # Both dialects, or SQLite builds a full unique index and admits one switched-off row.
            sqlite_where=text("enabled"),
            postgresql_where=text("enabled"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    provider: Mapped[str] = mapped_column(String(32))
    """The decision provider kind, one of ``DECISION_PROVIDERS``."""
    model: Mapped[str] = mapped_column(String(255))
    """The decision model, as the provider names it."""
    api_base: Mapped[str | None] = mapped_column(String(1024))
    encrypted_api_key: Mapped[str | None] = mapped_column(Text)
    api_key_last4: Mapped[str | None] = mapped_column(String(4))
    input_price_per_million: Mapped[Decimal] = mapped_column(UsdRate, default=Decimal(0), server_default="0")
    output_price_per_million: Mapped[Decimal] = mapped_column(UsdRate, default=Decimal(0), server_default="0")
    enabled: Mapped[bool] = mapped_column(default=False, server_default=false())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), onupdate=lambda: datetime.now(UTC))


SUBAGENT_OUTCOME_NONE = "none"
SUBAGENT_OUTCOME_ESTIMATED = "estimated"
SUBAGENT_OUTCOME_MEASURED = "measured"
SUBAGENT_OUTCOME_KINDS = (SUBAGENT_OUTCOME_NONE, SUBAGENT_OUTCOME_ESTIMATED, SUBAGENT_OUTCOME_MEASURED)
"""How much is known of what a routed subagent consumed: nothing, the harness's own count, or metered usage."""

BASELINE_REQUESTED = "requested"
BASELINE_PARENT = "parent"
BASELINE_SOURCES = (BASELINE_REQUESTED, BASELINE_PARENT)
"""Where a decision's baseline model came from: the model the spawn asked for, or the parent's."""

UNPRICED_BASELINE_UNRESOLVED = "baseline_unresolved"
UNPRICED_BASELINE = "baseline_unpriced"
UNPRICED_ACTUAL = "actual_unpriced"
UNPRICED_PER_REQUEST = "per_request_rate"
UNPRICED_REASONS = (UNPRICED_BASELINE_UNRESOLVED, UNPRICED_BASELINE, UNPRICED_ACTUAL, UNPRICED_PER_REQUEST)
"""Why a reported outcome carries no costs: the baseline names no priced model, or a rate is missing or flat."""


class SubagentDecision(Base):
    """One answered subagent model recommendation, and later what the subagent it started consumed.

    The id is the request id of the decision call, which its usage row carries
    as ``request_group_id``. The baseline is the model the subagent would have
    started on with no recommendation; the outcome columns stay empty until the
    harness reports the run. The task and its description are never stored.
    """

    __tablename__ = "subagent_decisions"
    __table_args__ = (
        Index("ix_subagent_decisions_workspace_id_created_at", "workspace_id", "created_at"),
        Index("ix_subagent_decisions_user_id_created_at", "user_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True)
    workspace_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("workspace.id", ondelete="CASCADE"))
    user_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id", ondelete="SET NULL"))
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    harness: Mapped[str] = mapped_column(String(16))
    agent_type: Mapped[str] = mapped_column(String(128))
    requested_model: Mapped[str | None] = mapped_column(String(256))
    parent_model: Mapped[str] = mapped_column(String(256))
    baseline_model: Mapped[str] = mapped_column(String(256))
    baseline_source: Mapped[str] = mapped_column(String(16))
    """One of ``BASELINE_SOURCES``."""
    recommended_model: Mapped[str] = mapped_column(String(256))
    router_cost: Mapped[Decimal | None] = mapped_column(UsdCost)
    """What the decision call itself was charged."""
    outcome_kind: Mapped[str] = mapped_column(
        String(16), default=SUBAGENT_OUTCOME_NONE, server_default=SUBAGENT_OUTCOME_NONE
    )
    """One of ``SUBAGENT_OUTCOME_KINDS``."""
    outcome_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ran_on: Mapped[str | None] = mapped_column(String(256))
    """The model the subagent ran on, as the harness reports it."""
    usage: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    """Token counts per model the subagent ran on."""
    input_tokens: Mapped[int | None] = mapped_column(BigInteger)
    output_tokens: Mapped[int | None] = mapped_column(BigInteger)
    cache_read_tokens: Mapped[int | None] = mapped_column(BigInteger)
    cache_write_tokens: Mapped[int | None] = mapped_column(BigInteger)
    baseline_model_key: Mapped[str | None] = mapped_column(String(256))
    """The ``<provider>:<model>`` the baseline was priced as."""
    baseline_cost: Mapped[Decimal | None] = mapped_column(UsdCost)
    """The subagent's tokens priced at the baseline model."""
    actual_cost: Mapped[Decimal | None] = mapped_column(UsdCost)
    unpriced_reason: Mapped[str | None] = mapped_column(String(32))
    """Why the two costs are empty though an outcome was reported."""
