import logging
import uuid
from collections.abc import Callable, Iterator

import pytest

from gateway.core.config import GatewayConfig
from gateway.log_config import logger as gateway_logger
from gateway.models.routing import MAX_CANDIDATES, PolicySpec
from gateway.services.catalog import OfferingRow, build_selector_index, reset_selector_index, set_selector_index
from gateway.services.routing import (
    BudgetState,
    DroppedCandidate,
    NoEligibleCandidatesError,
    RouterOrdering,
    compile_catalog_plan,
    compile_policy,
    selection_consults_router,
)
from gateway.services.tenancy import org_provider_key_service as org_store


@pytest.fixture
def router_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[], list[str]]]:
    """The ``gateway`` logger does not propagate (``log_config`` sets ``propagate=False``), so
    caplog's handler is attached to it directly. The once-per-process warned set is reset so an
    earlier test cannot suppress this one's warning.
    """
    monkeypatch.setattr("gateway.services.routing.backends._warned_missing", set())
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        yield lambda: [record.getMessage() for record in caplog.records if "router" in record.getMessage()]
    finally:
        gateway_logger.removeHandler(caplog.handler)


@pytest.fixture
def config() -> GatewayConfig:
    return GatewayConfig(
        master_key="test-master-key",
        model_discovery=False,
        providers={"openai": {"api_key": "sk-openai"}},
    )


def _spec(default: str, *on_failure: str) -> PolicySpec:
    return PolicySpec.model_validate({"select": [{"default": default}], "on_failure": list(on_failure)})


def test_a_resolvable_candidate_compiles(config: GatewayConfig) -> None:
    plan = compile_policy(config, "fast", _spec("openai:gpt-5-mini"))
    assert [attempt.model for attempt in plan.attempts] == ["gpt-5-mini"]


def test_a_policy_guardrail_reads_and_acts_as_a_request_entry_does(config: GatewayConfig) -> None:
    spec = PolicySpec.model_validate(
        {
            "select": [{"default": "openai:gpt-5-mini"}],
            "guardrails": [
                {"profile": "pii", "mode": "monitor", "on": ["input", "tool_results"]},
                {"profile": "prompt-injection", "mode": "block"},
            ],
        }
    )

    plan = compile_policy(config, "safe", spec)

    assert [(g.profile, g.mode, g.on) for g in plan.guardrails] == [
        ("pii", "monitor", ["input", "tool_results"]),
        ("prompt-injection", "block", ["input"]),
    ]


def test_every_candidate_unresolvable_is_a_502_about_provider_config(config: GatewayConfig) -> None:
    with pytest.raises(NoEligibleCandidatesError) as exc_info:
        compile_policy(config, "stale", _spec("nosuchprovider:some-model", "alsogone:other-model"))

    err = exc_info.value
    assert err.status_code == 502
    assert "resolve to a configured provider" in err.caller_detail
    assert "filtered" not in err.caller_detail
    assert "nosuchprovider" not in err.caller_detail
    assert "nosuchprovider" in err.operator_detail


def test_an_unresolvable_detail_keeps_the_exception_in_the_log(
    config: GatewayConfig, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`explain` returns a dropped candidate's detail and the usage row stores it for organization
    members to read, so the resolver's message, which can name provider config, goes to the log
    only.
    """
    leaked = "api_base https://internal-proxy.corp:8443 refused"

    def resolve(*args: object, **kwargs: object) -> object:
        raise ValueError(leaked)

    monkeypatch.setattr("gateway.services.routing.compiler.resolve_provider_selector", resolve)
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        with pytest.raises(NoEligibleCandidatesError) as exc_info:
            compile_policy(config, "stale", _spec("openai:gpt-5-mini"))
    finally:
        gateway_logger.removeHandler(caplog.handler)

    [dropped] = exc_info.value.dropped
    assert (dropped.selector, dropped.reason, dropped.detail) == (
        "openai:gpt-5-mini",
        "unresolvable",
        "could not be resolved to a provider",
    )
    assert leaked not in exc_info.value.caller_detail
    messages = [record.getMessage() for record in caplog.records]
    assert "Routing candidate 'openai:gpt-5-mini' does not resolve (ValueError)" in messages
    assert not any(leaked in message for message in messages)


def test_every_candidate_filtered_is_a_403_about_access(config: GatewayConfig) -> None:
    with pytest.raises(NoEligibleCandidatesError) as exc_info:
        compile_policy(config, "denied", _spec("openai:gpt-5-mini"), allowlist=["openai:something-else"])

    err = exc_info.value
    assert err.status_code == 403
    assert "filtered out before dispatch" in err.caller_detail
    assert "gpt-5-mini" not in err.caller_detail


def test_a_mixed_drop_reports_the_actionable_one(config: GatewayConfig) -> None:
    with pytest.raises(NoEligibleCandidatesError) as exc_info:
        compile_policy(config, "mixed", _spec("openai:gpt-5-mini", "nosuchprovider:x"), allowlist=["openai:other"])

    assert exc_info.value.status_code == 403
    assert {item.reason for item in exc_info.value.dropped} == {"not_allowed", "unresolvable"}


@pytest.fixture(autouse=True)
def _clean_org_restriction_cache() -> Iterator[None]:
    org_store._org_model_restrictions.clear()
    org_store._org_key_offers.clear()
    yield
    org_store._org_model_restrictions.clear()
    org_store._org_key_offers.clear()


def test_a_fallover_candidate_violating_the_org_restriction_is_dropped(config: GatewayConfig) -> None:
    workspace_id = uuid.uuid4()
    org_store._org_model_restrictions[(workspace_id, "anthropic")] = ["claude-3-opus"]

    plan = compile_policy(
        config,
        "restricted",
        _spec("anthropic:claude-3-opus", "anthropic:claude-3-haiku"),
        workspace_id=workspace_id,
    )

    assert [attempt.model for attempt in plan.attempts] == ["claude-3-opus"]


def test_a_dropped_org_candidate_reads_after_its_selector(config: GatewayConfig) -> None:
    workspace_id = uuid.uuid4()
    org_store._org_model_restrictions[(workspace_id, "anthropic")] = ["claude-3-opus"]
    org_store._org_key_offers[(workspace_id, "anthropic")] = org_store.KeyOffer(
        key_name="primary", offered={"claude-3-opus": True, "claude-3-haiku": False}
    )

    plan = compile_policy(
        config,
        "restricted",
        _spec("anthropic:claude-3-opus", "anthropic:claude-3-haiku", "anthropic:claude-unknown"),
        workspace_id=workspace_id,
    )

    assert [(item.selector, item.detail) for item in plan.dropped] == [
        ("anthropic:claude-3-haiku", "is offered by the organization's provider key but not serving"),
        ("anthropic:claude-unknown", "is not offered by the organization's provider key"),
    ]


def test_an_instance_addressed_candidate_ignores_the_org_restriction(config: GatewayConfig) -> None:
    """`openai` is a configured instance in `config`, so it never consults the organization overlay,
    even when a restriction is cached under the same provider name for this workspace.
    """
    workspace_id = uuid.uuid4()
    org_store._org_model_restrictions[(workspace_id, "openai")] = ["gpt-5-nano"]

    plan = compile_policy(config, "unaffected", _spec("openai:gpt-5-mini"), workspace_id=workspace_id)

    assert [attempt.model for attempt in plan.attempts] == ["gpt-5-mini"]


def _router_spec(*candidates: str) -> PolicySpec:
    pool = list(candidates) or ["openai:gpt-5-nano", "openai:gpt-5-mini"]
    return PolicySpec.model_validate(
        {
            "select": [{"router": "priority", "candidates": pool}, {"default": "openai:gpt-5-mini"}],
            "on_failure": [],
        }
    )


def test_no_ordering_serves_the_default_and_says_nothing(
    config: GatewayConfig, router_warnings: Callable[[], list[str]]
) -> None:
    """Compiling without an ordering is silent: a decline is normal operation, and ``explain`` and
    the CLI compile with no request. The warning for a backend this build lacks lives with the
    caller (see ``test_routing_decide``).
    """
    for ordering in (None, RouterOrdering([], rationale="no candidate is usable")):
        plan = compile_policy(config, "routed", _router_spec(), router_ordering=ordering)
        assert [attempt.model for attempt in plan.attempts] == ["gpt-5-mini"]
        assert plan.selection_reason == "default"
        assert plan.dropped == []
    assert compile_policy(config, "routed", _router_spec()).router_ordering is None
    declined = compile_policy(config, "routed", _router_spec(), router_ordering=RouterOrdering([], rationale="opt out"))
    assert declined.router_ordering is not None
    assert declined.router_ordering.rationale == "opt out"
    assert router_warnings() == []


def test_a_declined_ordering_stays_on_the_plan(config: GatewayConfig) -> None:
    ordering = RouterOrdering([], rationale="caller sent Otari-Router: off")

    plan = compile_policy(config, "routed", _router_spec(), router_ordering=ordering)

    assert plan.selection_reason == "default"
    assert plan.router_ordering is not None
    assert plan.router_ordering.selectors == []
    assert plan.router_ordering.rationale == "caller sent Otari-Router: off"


def test_a_candidate_the_router_pool_lost_is_dropped_with_its_reason(config: GatewayConfig) -> None:
    spec = PolicySpec.model_validate(
        {
            "select": [
                {
                    "router": "weighted",
                    "candidates": ["openai:gpt-5-nano", "openai:gpt-5-mini"],
                    "weights": {"openai:gpt-5-nano": 70, "openai:gpt-5-mini": 30},
                },
                {"default": "openai:gpt-5-mini"},
            ],
        }
    )
    ordering = RouterOrdering(
        ["openai:gpt-5-mini"],
        confidence=1.0,
        rationale="weighted split (openai:gpt-5-mini 100%)",
        dropped=[DroppedCandidate("openai:gpt-5-nano", "not_allowed", "is not in allowed_models for this caller")],
    )

    plan = compile_policy(config, "routed", spec, allowlist=["openai:gpt-5-mini"], router_ordering=ordering)

    assert [attempt.model for attempt in plan.attempts] == ["gpt-5-mini"]
    assert [(item.selector, item.reason) for item in plan.dropped] == [("openai:gpt-5-nano", "not_allowed")]


def test_a_candidate_dropped_twice_is_named_once(config: GatewayConfig) -> None:
    spec = PolicySpec.model_validate(
        {
            "select": [
                {"router": "priority", "candidates": ["openai:gpt-5-nano", "openai:gpt-5-mini"]},
                {"default": "openai:gpt-5-mini"},
            ],
            "on_failure": ["openai:gpt-5-nano"],
        }
    )
    ordering = RouterOrdering(
        ["openai:gpt-5-mini"],
        dropped=[DroppedCandidate("openai:gpt-5-nano", "not_allowed", "is not in allowed_models for this caller")],
    )

    plan = compile_policy(config, "routed", spec, allowlist=["openai:gpt-5-mini"], router_ordering=ordering)

    assert [item.selector for item in plan.dropped] == ["openai:gpt-5-nano"]


def test_an_ordering_a_condition_discarded_takes_its_drops_with_it(config: GatewayConfig) -> None:
    spec = PolicySpec.model_validate(
        {
            "select": [
                {"when": {"budget_used_pct": {"gte": 80}}, "target": "openai:gpt-5-mini"},
                {"router": "priority", "candidates": ["openai:gpt-5-nano", "openai:gpt-5-mini"]},
                {"default": "openai:gpt-5-mini"},
            ]
        }
    )
    ranked = RouterOrdering(
        ["openai:gpt-5-mini"],
        dropped=[DroppedCandidate("openai:gpt-5-nano", "not_allowed", "is not in allowed_models for this caller")],
    )
    declined = RouterOrdering(
        [],
        rationale="no candidate in the pool is usable by this caller",
        dropped=[DroppedCandidate("openai:gpt-5-nano", "not_allowed", "is not in allowed_models for this caller")],
    )

    for ordering in (ranked, declined):
        plan = compile_policy(config, "routed", spec, budget=BudgetState(used_pct=95.0), router_ordering=ordering)
        assert plan.selection_reason == "condition:budget_used_pct"
        assert plan.router_ordering is None
        assert plan.dropped == []


def test_a_router_ranking_becomes_the_whole_plan(config: GatewayConfig) -> None:
    spec = PolicySpec.model_validate(
        {
            "select": [
                {"router": "priority", "candidates": ["openai:gpt-5-nano", "openai:gpt-5-mini"]},
                {"default": "openai:gpt-5-mini"},
            ],
            "on_failure": ["openai:gpt-5"],
        }
    )
    ordering = RouterOrdering(["openai:gpt-5-nano", "openai:gpt-5-mini"], confidence=0.8, rationale="priority order")

    plan = compile_policy(config, "routed", spec, router_ordering=ordering)

    assert [attempt.model for attempt in plan.attempts] == ["gpt-5-nano", "gpt-5-mini", "gpt-5"]
    assert plan.selection_reason == "router:priority"
    assert [attempt.selection_reason for attempt in plan.attempts] == [
        "router:priority",
        "router:priority",
        "on_failure",
    ]
    assert plan.router_ordering is not None
    assert plan.router_ordering.confidence == 0.8


def test_a_routed_candidate_the_caller_may_not_use_is_still_dropped(config: GatewayConfig) -> None:
    """The pool is filtered before ranking (see ``services/routing/decide``). A stale ordering, or a
    backend returning something outside the pool, must not become an access-control bypass.
    """
    ordering = RouterOrdering(["openai:gpt-5-nano", "openai:gpt-5-mini"], rationale="priority order")

    plan = compile_policy(
        config,
        "routed",
        _router_spec(),
        allowlist=["openai:gpt-5-mini"],
        router_ordering=ordering,
    )

    assert [attempt.model for attempt in plan.attempts] == ["gpt-5-mini"]
    assert [dropped.reason for dropped in plan.dropped] == ["not_allowed"]


def test_a_condition_ahead_of_the_router_means_the_router_is_not_consulted() -> None:
    """A ``when`` entry ahead of the router wins outright and the ranking is thrown away, so asking
    a backend for one would log a decision the request did not use. The pipeline gates on this
    before it ranks.
    """
    spec = PolicySpec.model_validate(
        {
            "select": [
                {"when": {"budget_used_pct": {"gte": 80}}, "target": "openai:gpt-5-nano"},
                {"router": "priority", "candidates": ["openai:gpt-5-nano", "openai:gpt-5-mini"]},
                {"default": "openai:gpt-5-mini"},
            ]
        }
    )

    assert not selection_consults_router(spec, budget=BudgetState(used_pct=95.0))
    assert selection_consults_router(spec, budget=BudgetState(used_pct=10.0))


def test_a_policy_with_no_router_never_consults_one() -> None:
    assert not selection_consults_router(_spec("openai:gpt-5-mini"))


def test_a_bare_router_policy_always_consults_it() -> None:
    assert selection_consults_router(_router_spec())


_CATALOG_ID = "acme/m1"


@pytest.fixture
def catalog_config() -> GatewayConfig:
    return GatewayConfig(
        master_key="test-master-key",
        model_discovery=False,
        providers={"openai": {"api_key": "sk-openai"}, "anthropic": {"api_key": "sk-ant"}},
    )


def _install_catalog(*rows: OfferingRow) -> None:
    identities: dict[str, tuple[str, tuple[str, ...]]] = {}
    for row in rows:
        slug = "acme/solo" if row.selector.endswith("solo") else _CATALOG_ID
        key, members = identities.get(slug, (slug, ()))
        identities[slug] = (key, (*members, row.selector))
    set_selector_index(build_selector_index(rows, identities))


@pytest.fixture(autouse=True)
def _clean_selector_index() -> Iterator[None]:
    yield
    reset_selector_index()


def test_a_catalog_id_compiles_to_its_offerings_in_order(catalog_config: GatewayConfig) -> None:
    _install_catalog(
        OfferingRow("anthropic:m1-b", "anthropic", "anthropic", 2.0),
        OfferingRow("openai:m1-c", "openai", "openai", None),
        OfferingRow("openai:m1-a", "openai", "openai", 1.0),
    )

    plan = compile_catalog_plan(catalog_config, _CATALOG_ID)

    assert plan is not None
    assert plan.policy_name == _CATALOG_ID
    assert [(attempt.instance, attempt.model) for attempt in plan.attempts] == [
        ("openai", "m1-a"),
        ("anthropic", "m1-b"),
        ("openai", "m1-c"),
    ]
    assert [attempt.selection_reason for attempt in plan.attempts] == ["catalog", "on_failure", "on_failure"]
    assert {attempt.display_model for attempt in plan.attempts} == {_CATALOG_ID}


def test_a_catalog_plan_drops_an_offering_the_caller_may_not_use(catalog_config: GatewayConfig) -> None:
    _install_catalog(
        OfferingRow("openai:m1-a", "openai", "openai", 1.0),
        OfferingRow("anthropic:m1-b", "anthropic", "anthropic", 2.0),
    )

    plan = compile_catalog_plan(catalog_config, _CATALOG_ID, allowlist=["anthropic:m1-b"])

    assert plan is not None
    assert [(attempt.instance, attempt.model) for attempt in plan.attempts] == [("anthropic", "m1-b")]
    assert [attempt.selection_reason for attempt in plan.attempts] == ["catalog"]
    assert [(item.selector, item.reason) for item in plan.dropped] == [("openai:m1-a", "not_allowed")]


def test_a_catalog_plan_is_capped(catalog_config: GatewayConfig) -> None:
    _install_catalog(*(OfferingRow(f"openai:m1-{n}", "openai", "openai", float(n)) for n in range(MAX_CANDIDATES + 1)))

    plan = compile_catalog_plan(catalog_config, _CATALOG_ID)

    assert plan is not None
    assert len(plan.attempts) == MAX_CANDIDATES
    assert [item.reason for item in plan.dropped] == ["over_cap"]


@pytest.mark.parametrize(
    ("model_selector", "allowlist"),
    [
        ("openai:m1-a", None),
        ("nope", None),
        ("acme/solo", None),
        (_CATALOG_ID, ["openai:something-else"]),
    ],
)
def test_a_name_with_no_offering_to_fall_back_to_compiles_to_nothing(
    catalog_config: GatewayConfig, model_selector: str, allowlist: list[str] | None
) -> None:
    _install_catalog(
        OfferingRow("openai:m1-a", "openai", "openai", 1.0),
        OfferingRow("anthropic:m1-b", "anthropic", "anthropic", 2.0),
        OfferingRow("openai:m1-solo", "openai", "openai", 1.0),
    )

    assert compile_catalog_plan(catalog_config, model_selector, allowlist=allowlist) is None


def test_an_alias_claims_its_name_before_the_catalog(catalog_config: GatewayConfig) -> None:
    _install_catalog(
        OfferingRow("openai:m1-a", "openai", "openai", 1.0),
        OfferingRow("anthropic:m1-b", "anthropic", "anthropic", 2.0),
    )
    catalog_config.aliases = {_CATALOG_ID: "anthropic:m1-b"}

    assert compile_catalog_plan(catalog_config, _CATALOG_ID) is None


def test_a_catalog_offering_with_no_stored_credential_stays_in_the_plan(
    catalog_config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    catalog_config.providers["anthropic"] = {}
    _install_catalog(
        OfferingRow("openai:m1-a", "openai", "openai", 1.0),
        OfferingRow("anthropic:m1-b", "anthropic", "anthropic", 2.0),
    )

    plan = compile_catalog_plan(catalog_config, _CATALOG_ID)

    assert plan is not None
    assert [(attempt.instance, attempt.model) for attempt in plan.attempts] == [
        ("openai", "m1-a"),
        ("anthropic", "m1-b"),
    ]
