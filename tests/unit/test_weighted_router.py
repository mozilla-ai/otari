from __future__ import annotations

import asyncio
import random
import uuid
from collections import Counter

import pytest
from pydantic import ValidationError

from gateway.core.config import GatewayConfig
from gateway.models.routing import PolicySpec
from gateway.services.routing.backends import (
    WEIGHTED_BACKEND,
    RoutingContext,
    backend_is_weighted,
    get_router_backend,
)
from gateway.services.routing.compiler import compile_policy
from gateway.services.routing.decide import RoutingSignal, decide_ordering, explain_router_ordering
from gateway.services.routing.weighted import (
    WeightedRouterBackend,
    declared_shares,
    describe_split,
    explain_ordering,
    weighted_ordering,
)


@pytest.fixture
def config() -> GatewayConfig:
    return GatewayConfig(
        master_key="test-master-key",
        model_discovery=False,
        providers={
            "openai": {"api_key": "sk-openai"},
            "anthropic": {"api_key": "sk-anthropic"},
            "mistral": {"api_key": "sk-mistral"},
        },
    )


_WORKSPACE = uuid.UUID("00000000-0000-4000-8000-00000000d3fa")


def _spec(
    weights: dict[str, float],
    *,
    candidates: list[str] | None = None,
    default: str = "openai:gpt-5",
    on_failure: list[str] | None = None,
) -> PolicySpec:
    return PolicySpec.model_validate(
        {
            "select": [
                {
                    "router": WEIGHTED_BACKEND,
                    "candidates": candidates or ["openai:gpt-5", "anthropic:claude-sonnet-4-5"],
                    "weights": weights,
                },
                {"default": default},
            ],
            "on_failure": on_failure or [],
        }
    )


def _rank(pool: list[str], weights: dict[str, float], seed: int = 0) -> list[str]:
    backend = WeightedRouterBackend(random.Random(seed))
    ctx = RoutingContext(user_id="alice", default_model=pool[-1], candidate_pool=pool, weights=weights)
    return asyncio.run(backend.rank(ctx)).ordered_models


def test_weights_are_normalized_not_percentages() -> None:
    pool = ["a:b", "c:d"]
    assert declared_shares({"a:b": 7, "c:d": 3}, pool) == declared_shares({"a:b": 70, "c:d": 30}, pool)


def test_a_weighted_entry_requires_weights() -> None:
    with pytest.raises(ValidationError, match="needs `weights`"):
        PolicySpec.model_validate(
            {
                "select": [
                    {"router": WEIGHTED_BACKEND, "candidates": ["openai:gpt-5", "openai:gpt-5-mini"]},
                    {"default": "openai:gpt-5"},
                ]
            }
        )


def test_weights_are_refused_on_any_other_entry() -> None:
    with pytest.raises(ValidationError, match="only applies to a `router: weighted` entry"):
        PolicySpec.model_validate(
            {
                "select": [
                    {
                        "router": "priority",
                        "candidates": ["openai:gpt-5", "openai:gpt-5-mini"],
                        "weights": {"openai:gpt-5": 1},
                    },
                    {"default": "openai:gpt-5"},
                ]
            }
        )
    with pytest.raises(ValidationError, match="only applies to a `router: weighted` entry"):
        PolicySpec.model_validate({"select": [{"default": "openai:gpt-5", "weights": {"openai:gpt-5": 1}}]})


@pytest.mark.parametrize("weight", [-1, float("inf"), float("nan")])
def test_a_weight_must_be_finite_and_non_negative(weight: float) -> None:
    with pytest.raises(ValidationError, match="finite, non-negative"):
        _spec({"openai:gpt-5": weight, "anthropic:claude-sonnet-4-5": 1})


def test_an_all_zero_split_is_refused() -> None:
    with pytest.raises(ValidationError, match="every weight is 0"):
        _spec({"openai:gpt-5": 0, "anthropic:claude-sonnet-4-5": 0})


def test_a_weight_key_must_name_a_candidate() -> None:
    with pytest.raises(ValidationError, match="do not name a candidate"):
        _spec({"openai:gpt-4": 5, "anthropic:claude-sonnet-4-5": 5})


def test_the_default_target_may_be_weighted() -> None:
    spec = _spec(
        {"openai:gpt-5-mini": 1, "openai:gpt-5": 1},
        candidates=["openai:gpt-5-mini", "anthropic:claude-sonnet-4-5"],
        default="openai:gpt-5",
    )
    assert spec.router_weights["openai:gpt-5"] == 1
    assert "openai:gpt-5" in spec.router_candidates


def test_a_weighted_policy_is_dynamic_and_names_its_backend() -> None:
    spec = _spec({"openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30})
    assert spec.is_dynamic
    assert spec.router_backend == WEIGHTED_BACKEND


def test_the_head_follows_the_weights() -> None:
    pool = ["openai:gpt-5", "anthropic:claude-sonnet-4-5"]
    weights = {"openai:gpt-5": 70.0, "anthropic:claude-sonnet-4-5": 30.0}
    rng = random.Random(7)
    heads = Counter(weighted_ordering(pool, weights, rng)[0] for _ in range(4000))
    assert 0.65 < heads["openai:gpt-5"] / 4000 < 0.75


def test_the_whole_pool_is_ordered_so_a_failure_stays_balanced() -> None:
    pool = ["openai:gpt-5", "anthropic:claude-sonnet-4-5", "mistral:mistral-large-latest"]
    ordered = _rank(
        pool,
        {"openai:gpt-5": 5, "anthropic:claude-sonnet-4-5": 3, "mistral:mistral-large-latest": 2},
    )
    assert sorted(ordered) == sorted(pool)


def test_a_zero_weight_candidate_is_drained_not_removed() -> None:
    pool = ["openai:gpt-5", "openai:gpt-5-mini"]
    weights: dict[str, float] = {"openai:gpt-5": 1, "openai:gpt-5-mini": 0}
    for seed in range(25):
        assert _rank(pool, weights, seed=seed) == ["openai:gpt-5", "openai:gpt-5-mini"]
    assert declared_shares(weights, pool)["openai:gpt-5-mini"] == 0.0


def test_a_zero_weight_candidate_never_wins_the_boundary_draw() -> None:
    class _Ceiling(random.Random):
        def random(self) -> float:
            return 1.0

    ordered = weighted_ordering(
        ["openai:gpt-5", "openai:gpt-5-mini"],
        {"openai:gpt-5": 1, "openai:gpt-5-mini": 0},
        _Ceiling(),
    )
    assert ordered[0] == "openai:gpt-5"


def test_a_fully_drained_pool_serves_its_one_survivor() -> None:
    assert declared_shares({"a:b": 0}, ["a:b"]) == {"a:b": 100.0}


def test_a_drained_pool_reports_the_head_that_actually_serves() -> None:
    pool = ["openai:gpt-5", "openai:gpt-5-mini"]
    weights: dict[str, float] = {"openai:gpt-5": 0, "openai:gpt-5-mini": 0}
    assert declared_shares(weights, pool) == {"openai:gpt-5": 100.0, "openai:gpt-5-mini": 0.0}
    for seed in range(10):
        assert weighted_ordering(pool, weights, random.Random(seed)) == pool


def test_a_drained_pool_agrees_between_the_split_and_the_ordering() -> None:
    pool = ["a:b", "c:d", "e:f"]
    weights: dict[str, float] = {"a:b": 0, "c:d": 0, "e:f": 0}
    shares = declared_shares(weights, pool)
    heaviest = max(shares, key=lambda selector: shares[selector])
    for seed in range(10):
        assert weighted_ordering(pool, weights, random.Random(seed))[0] == heaviest
    assert explain_ordering(pool, weights)[0] == heaviest


def test_the_zero_weight_tail_keeps_declared_order() -> None:
    ordered = weighted_ordering(["a:b", "c:d", "e:f"], {"c:d": 0, "e:f": 0, "a:b": 1}, random.Random(1))
    assert ordered == ["a:b", "c:d", "e:f"]


def test_the_backend_declines_when_no_candidate_is_usable() -> None:
    backend = WeightedRouterBackend(random.Random(0))
    decision = asyncio.run(
        backend.rank(RoutingContext(user_id="alice", default_model="openai:gpt-5", candidate_pool=[]))
    )
    assert decision.ordered_models == []


def test_the_backend_declines_a_policy_with_no_weights() -> None:
    backend = WeightedRouterBackend(random.Random(0))
    decision = asyncio.run(
        backend.rank(
            RoutingContext(user_id="alice", default_model="openai:gpt-5", candidate_pool=["openai:gpt-5", "a:b"])
        )
    )
    assert decision.ordered_models == []
    assert "no weights" in decision.rationale


def test_a_weighted_decision_is_not_logged_per_request() -> None:
    backend = WeightedRouterBackend(random.Random(0))
    decision = asyncio.run(
        backend.rank(
            RoutingContext(
                user_id="alice",
                default_model="openai:gpt-5",
                candidate_pool=["openai:gpt-5", "anthropic:claude-sonnet-4-5"],
                weights={"openai:gpt-5": 1, "anthropic:claude-sonnet-4-5": 1},
            )
        )
    )
    assert decision.log_decision is False


def test_the_backend_is_registered() -> None:
    assert isinstance(get_router_backend(WEIGHTED_BACKEND), WeightedRouterBackend)
    assert isinstance(get_router_backend(" Weighted "), WeightedRouterBackend)
    assert backend_is_weighted(" WEIGHTED ")


def test_the_ordering_becomes_the_plan_ahead_of_on_failure(config: GatewayConfig) -> None:
    spec = _spec(
        {"openai:gpt-5": 1, "anthropic:claude-sonnet-4-5": 0},
        on_failure=["mistral:mistral-large-latest"],
    )
    ordering = asyncio.run(
        decide_ordering(
            config,
            spec,
            policy_name="balanced",
            user_id="alice",
            allowlist=None,
            signal=RoutingSignal(),
        )
    )
    assert ordering is not None
    plan = compile_policy(config, "balanced", spec, user_id="alice", router_ordering=ordering)
    assert [f"{attempt.instance}:{attempt.model}" for attempt in plan.attempts] == [
        "openai:gpt-5",
        "anthropic:claude-sonnet-4-5",
        "mistral:mistral-large-latest",
    ]
    assert plan.selection_reason == f"router:{WEIGHTED_BACKEND}"
    assert plan.attempts[-1].selection_reason == "on_failure"


def test_the_caller_can_opt_out_and_get_the_default(config: GatewayConfig) -> None:
    spec = _spec({"openai:gpt-5": 1, "anthropic:claude-sonnet-4-5": 99})
    ordering = asyncio.run(
        decide_ordering(
            config,
            spec,
            policy_name="balanced",
            user_id="alice",
            allowlist=None,
            signal=RoutingSignal(opted_out=True),
        )
    )
    assert ordering is not None
    assert ordering.selectors == []
    plan = compile_policy(config, "balanced", spec, user_id="alice", router_ordering=ordering)
    assert f"{plan.head.instance}:{plan.head.model}" == "openai:gpt-5"
    assert plan.selection_reason == "default"


def test_a_filtered_pool_only_ranks_what_the_caller_may_use(config: GatewayConfig) -> None:
    spec = _spec({"openai:gpt-5": 99, "anthropic:claude-sonnet-4-5": 1})
    ordering = asyncio.run(
        decide_ordering(
            config,
            spec,
            policy_name="balanced",
            user_id="alice",
            allowlist=["anthropic:*"],
            signal=RoutingSignal(),
        )
    )
    assert ordering is not None
    assert ordering.selectors == ["anthropic:claude-sonnet-4-5"]


def test_explain_shows_the_split_rather_than_the_decline_path(config: GatewayConfig) -> None:
    spec = _spec({"openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30})
    ordering, shares = explain_router_ordering(config, spec)
    assert ordering is not None
    assert ordering.selectors == ["openai:gpt-5", "anthropic:claude-sonnet-4-5"]
    assert [(item.selector, round(item.share_pct)) for item in shares] == [
        ("openai:gpt-5", 70),
        ("anthropic:claude-sonnet-4-5", 30),
    ]
    assert shares[0].canonical == "openai:gpt-5"


def test_explain_is_deterministic(config: GatewayConfig) -> None:
    spec = _spec({"openai:gpt-5": 50, "anthropic:claude-sonnet-4-5": 50})
    first, _ = explain_router_ordering(config, spec)
    second, _ = explain_router_ordering(config, spec)
    assert first is not None and second is not None
    assert first.selectors == second.selectors


def test_explain_renormalizes_over_what_the_caller_may_use(config: GatewayConfig) -> None:
    spec = _spec({"openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30})
    _, shares = explain_router_ordering(config, spec, allowlist=["anthropic:*"])
    assert [(item.selector, item.share_pct) for item in shares] == [("anthropic:claude-sonnet-4-5", 100.0)]


def test_explain_keeps_a_filtered_candidate_in_the_dropped_list(config: GatewayConfig) -> None:
    spec = _spec({"openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30})
    ordering, _ = explain_router_ordering(config, spec, allowlist=["anthropic:*"])
    plan = compile_policy(config, "balanced", spec, allowlist=["anthropic:*"], router_ordering=ordering)
    assert [(item.selector, item.reason) for item in plan.dropped] == [("openai:gpt-5", "not_allowed")]


def test_explain_names_every_candidate_when_the_whole_split_is_filtered_out(
    config: GatewayConfig,
) -> None:
    spec = _spec(
        {"openai:gpt-5": 70, "anthropic:claude-sonnet-4-5": 30},
        on_failure=["mistral:mistral-large-latest"],
    )
    allowlist = ["mistral:*"]
    ordering, shares = explain_router_ordering(config, spec, allowlist=allowlist)
    assert shares == []
    assert ordering is not None
    plan = compile_policy(config, "balanced", spec, allowlist=allowlist, router_ordering=ordering)
    assert [f"{attempt.instance}:{attempt.model}" for attempt in plan.attempts] == ["mistral:mistral-large-latest"]
    assert [(item.selector, item.reason) for item in plan.dropped] == [
        ("openai:gpt-5", "not_allowed"),
        ("anthropic:claude-sonnet-4-5", "not_allowed"),
    ]


def test_explain_declines_for_a_router_this_build_does_not_have(config: GatewayConfig) -> None:
    retired = PolicySpec.model_validate(
        {
            "select": [
                {"router": "knn", "candidates": ["openai:gpt-5", "openai:gpt-5-mini"]},
                {"default": "openai:gpt-5"},
            ]
        }
    )
    assert explain_router_ordering(config, retired) == (None, [])


def test_describe_split_and_explain_ordering_agree() -> None:
    pool = ["a:b", "c:d"]
    weights = {"a:b": 1, "c:d": 3}
    assert explain_ordering(pool, weights) == ["c:d", "a:b"]
    assert describe_split(pool, weights) == "c:d 75%, a:b 25%"


def _rank_for(
    affinity: str | None,
    *,
    user_id: str = "alice",
    workspace_id: uuid.UUID | None = None,
    weights: dict[str, float] | None = None,
    backend: WeightedRouterBackend | None = None,
) -> list[str]:
    pool = ["ollama:a", "ollama:b", "ollama:c"]
    ctx = RoutingContext(
        user_id=user_id,
        default_model=pool[0],
        candidate_pool=pool,
        workspace_id=workspace_id,
        weights=weights if weights is not None else {"ollama:a": 1, "ollama:b": 1, "ollama:c": 1},
        affinity=affinity,
    )
    return asyncio.run((backend or WeightedRouterBackend()).rank(ctx)).ordered_models


def test_every_turn_of_a_conversation_gets_the_same_ordering() -> None:
    first = _rank_for("conversation:c-1")
    assert all(_rank_for("conversation:c-1") == first for _ in range(50))


def test_conversations_still_spread_across_the_pool() -> None:
    heads = Counter(_rank_for(f"conversation:c-{i}")[0] for i in range(600))
    assert set(heads) == {"ollama:a", "ollama:b", "ollama:c"}
    assert all(count > 120 for count in heads.values())


def test_the_same_conversation_id_from_another_user_draws_independently() -> None:
    orderings = {tuple(_rank_for("conversation:shared", user_id=f"u{i}")) for i in range(30)}
    assert len(orderings) > 1


def test_the_same_conversation_in_another_workspace_draws_independently() -> None:
    orderings = {tuple(_rank_for("conversation:shared", workspace_id=uuid.uuid4())) for _ in range(30)}
    assert len(orderings) > 1


def test_the_weights_split_conversations() -> None:
    weights: dict[str, float] = {"ollama:a": 6, "ollama:b": 3, "ollama:c": 1}
    heads = Counter(_rank_for(f"conversation:c-{i}", weights=weights)[0] for i in range(2000))
    assert 1050 < heads["ollama:a"] < 1350
    assert 450 < heads["ollama:b"] < 750
    assert 120 < heads["ollama:c"] < 280


def test_a_drained_provider_never_heads_a_conversation() -> None:
    weights: dict[str, float] = {"ollama:a": 1, "ollama:b": 1, "ollama:c": 0}
    for i in range(200):
        assert _rank_for(f"conversation:c-{i}", weights=weights)[-1] == "ollama:c"


def test_a_conversation_draw_leaves_the_shared_stream_alone() -> None:
    shared = random.Random(7)
    untouched = random.Random(7)
    backend = WeightedRouterBackend(shared)
    for i in range(20):
        _rank_for(f"conversation:c-{i}", backend=backend)
    assert shared.getstate() == untouched.getstate()


def test_a_request_with_no_conversation_draws_afresh() -> None:
    assert len({tuple(_rank_for(None)) for _ in range(50)}) > 1


@pytest.mark.parametrize(
    ("signal", "expected"),
    [
        (RoutingSignal(conversation_id="c", prompt_cache_key="k", opening="o"), "conversation:c"),
        (RoutingSignal(prompt_cache_key="k", opening="o"), "prompt_cache_key:k"),
        (RoutingSignal(opening="o"), "opening:o"),
        (RoutingSignal(), None),
    ],
)
def test_affinity_prefers_the_conversation_id_then_cache_key_then_opening(
    signal: RoutingSignal, expected: str | None
) -> None:
    from gateway.services.routing.decide import _affinity

    assert _affinity(signal) == expected
