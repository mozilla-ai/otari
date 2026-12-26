from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterator
from decimal import Decimal

import pytest
from pydantic import ValidationError

from gateway.core.config import GatewayConfig
from gateway.log_config import logger as gateway_logger
from gateway.models.routing import PolicySpec
from gateway.services.provider_kwargs import ResolvedProvider, resolve_provider_selector
from gateway.services.routing.backends import (
    RoutingContext,
    RoutingDecision,
    clear_router_backend_cache,
    get_router_backend,
)
from gateway.services.routing.compiler import compile_policy
from gateway.services.routing.decide import RoutingSignal, decide_ordering, explain_router_ordering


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
        providers={"openai": {"api_key": "sk-openai"}, "anthropic": {"api_key": "sk-anthropic"}},
    )


def _spec(*candidates: str, default: str = "openai:gpt-5", backend: str = "priority") -> PolicySpec:
    return PolicySpec.model_validate(
        {
            "select": [
                {"router": backend, "candidates": list(candidates) or ["openai:gpt-5-mini", "openai:gpt-5"]},
                {"default": default},
            ]
        }
    )


def _signal(**kw: object) -> RoutingSignal:
    return RoutingSignal(**kw)  # type: ignore[arg-type]


def test_a_router_entry_requires_candidates() -> None:
    with pytest.raises(ValidationError, match="needs `candidates`"):
        PolicySpec.model_validate({"select": [{"router": "priority"}, {"default": "openai:gpt-5"}]})


def test_a_router_entry_needs_at_least_two_candidates() -> None:
    with pytest.raises(ValidationError, match="at least 2 `candidates`"):
        PolicySpec.model_validate(
            {"select": [{"router": "priority", "candidates": ["openai:gpt-5"]}, {"default": "openai:gpt-5"}]}
        )


def test_candidates_are_rejected_on_a_static_entry() -> None:
    with pytest.raises(ValidationError, match="only applies to a `router` entry"):
        PolicySpec.model_validate({"select": [{"default": "openai:gpt-5", "candidates": ["openai:gpt-5-mini"]}]})


def test_duplicate_candidates_are_refused() -> None:
    with pytest.raises(ValidationError, match="listed twice"):
        PolicySpec.model_validate(
            {
                "select": [
                    {"router": "priority", "candidates": ["openai:gpt-5", "openai:gpt-5"]},
                    {"default": "openai:gpt-5"},
                ]
            }
        )


def test_the_default_target_joins_the_pool_as_its_last_resort() -> None:
    spec = _spec("openai:gpt-5-nano", "openai:gpt-5-mini", default="openai:gpt-5")
    assert spec.router_candidates == ["openai:gpt-5-nano", "openai:gpt-5-mini", "openai:gpt-5"]
    listed = _spec("openai:gpt-5-mini", "openai:gpt-5", default="openai:gpt-5")
    assert listed.router_candidates == ["openai:gpt-5-mini", "openai:gpt-5"]


def test_the_candidate_cap_counts_the_whole_routed_pool() -> None:
    with pytest.raises(ValidationError, match="at most 5 candidates"):
        PolicySpec.model_validate(
            {
                "select": [
                    {
                        "router": "priority",
                        "candidates": [
                            "openai:a",
                            "openai:b",
                            "openai:c",
                            "openai:d",
                            "openai:e",
                        ],
                    },
                    {"default": "openai:f"},
                ]
            }
        )


def test_a_router_policy_is_dynamic_and_its_candidates_are_validated_selectors() -> None:
    spec = _spec("openai:gpt-5-mini", "anthropic:claude-haiku-4-5")
    assert spec.is_dynamic is True
    assert spec.router_backend == "priority"
    assert "anthropic:claude-haiku-4-5" in spec.static_selectors()


def test_an_unknown_backend_resolves_to_none_rather_than_raising() -> None:
    clear_router_backend_cache()
    assert get_router_backend("custom") is None


@pytest.mark.asyncio
async def test_an_unknown_backend_warns_once_per_policy(
    config: GatewayConfig, router_warnings: Callable[[], list[str]]
) -> None:
    unknown = _spec(backend="custom")
    for _ in range(3):
        ordering = await decide_ordering(
            config, unknown, policy_name="first", user_id="u", allowlist=None, signal=_signal()
        )
    assert ordering is None
    warnings = router_warnings()
    assert len(warnings) == 1
    assert "first" in warnings[0]
    assert "custom" in warnings[0]
    assert "openai:gpt-5" in warnings[0]

    await decide_ordering(config, unknown, policy_name="second", user_id="u", allowlist=None, signal=_signal())
    assert len(router_warnings()) == 2


@pytest.mark.asyncio
async def test_a_decline_is_not_warned_about(
    config: GatewayConfig, recorder: _Recorder, router_warnings: Callable[[], list[str]]
) -> None:
    await decide_ordering(
        config, _spec(), policy_name="smart", user_id="u", allowlist=None, signal=_signal(opted_out=True)
    )
    assert router_warnings() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("router", ["knn", "noop"])
async def test_a_config_policy_naming_a_retired_router_serves_its_default(
    config: GatewayConfig, router_warnings: Callable[[], list[str]], router: str
) -> None:
    """A ``config.yml`` policy is not migrated, so a retired router is an unknown one: no ordering, one warning."""
    retired = _spec(backend=router)
    assert get_router_backend(router) is None

    ordering = await decide_ordering(
        config, retired, policy_name="smart", user_id="u", allowlist=None, signal=_signal()
    )

    assert ordering is None
    plan = compile_policy(config, "smart", retired, router_ordering=ordering)
    assert plan.selection_reason == "default"
    assert [attempt.model for attempt in plan.attempts] == ["gpt-5"]
    warnings = router_warnings()
    assert len(warnings) == 1
    assert f"'{router}'" in warnings[0]
    assert router not in warnings[0].split("Available backends:")[1]


@pytest.mark.asyncio
async def test_same_named_policies_in_two_workspaces_each_warn_once(
    config: GatewayConfig, router_warnings: Callable[[], list[str]]
) -> None:
    unknown = _spec(backend="custom")
    for workspace_id in (uuid.uuid4(), uuid.uuid4()):
        for _ in range(2):
            await decide_ordering(
                config,
                unknown,
                policy_name="smart",
                user_id="u",
                allowlist=None,
                signal=_signal(),
                workspace_id=workspace_id,
            )
    assert len(router_warnings()) == 2


class _Recorder:
    def __init__(self) -> None:
        self.seen: RoutingContext | None = None

    async def rank(self, ctx: RoutingContext) -> RoutingDecision:
        self.seen = ctx
        return RoutingDecision(ordered_models=list(ctx.candidate_pool), confidence=1.0, rationale="recorded")


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    backend = _Recorder()
    monkeypatch.setattr("gateway.services.routing.decide.get_router_backend", lambda name: backend)
    return backend


@pytest.mark.asyncio
async def test_a_policy_without_a_router_is_not_asked(config: GatewayConfig) -> None:
    static = PolicySpec.model_validate({"select": [{"default": "openai:gpt-5"}]})
    assert (
        await decide_ordering(config, static, policy_name="fast", user_id="u", allowlist=None, signal=_signal()) is None
    )


@pytest.mark.asyncio
async def test_a_surface_with_no_request_is_not_asked(config: GatewayConfig, recorder: _Recorder) -> None:
    assert await decide_ordering(config, _spec(), policy_name="smart", user_id="u", allowlist=None, signal=None) is None
    assert recorder.seen is None


@pytest.mark.asyncio
async def test_the_caller_opt_out_declines_without_asking(config: GatewayConfig, recorder: _Recorder) -> None:
    ordering = await decide_ordering(
        config, _spec(), policy_name="smart", user_id="u", allowlist=None, signal=_signal(opted_out=True)
    )
    assert ordering is not None
    assert ordering.selectors == []
    assert "Otari-Router: off" in ordering.rationale
    assert recorder.seen is None


@pytest.mark.asyncio
async def test_the_pool_is_filtered_before_the_backend_sees_it(config: GatewayConfig, recorder: _Recorder) -> None:
    ordering = await decide_ordering(
        config,
        _spec("openai:gpt-5-mini", "anthropic:claude-haiku-4-5"),
        policy_name="smart",
        user_id="u",
        allowlist=["openai:*"],
        signal=_signal(),
    )

    assert recorder.seen is not None
    assert recorder.seen.candidate_pool == ["openai:gpt-5-mini", "openai:gpt-5"]
    assert ordering is not None
    assert "anthropic:claude-haiku-4-5" not in ordering.selectors
    assert [(item.selector, item.reason) for item in ordering.dropped] == [
        ("anthropic:claude-haiku-4-5", "not_allowed")
    ]


@pytest.mark.asyncio
async def test_an_unresolvable_candidate_is_left_out(config: GatewayConfig, recorder: _Recorder) -> None:
    ordering = await decide_ordering(
        config,
        _spec("openai:gpt-5-mini", "not-a-provider:whatever"),
        policy_name="smart",
        user_id="u",
        allowlist=None,
        signal=_signal(),
    )
    assert recorder.seen is not None
    assert "not-a-provider:whatever" not in recorder.seen.candidate_pool
    assert ordering is not None
    assert [(item.selector, item.reason) for item in ordering.dropped] == [("not-a-provider:whatever", "unresolvable")]


@pytest.mark.asyncio
async def test_an_unresolvable_detail_keeps_the_exception_in_the_log(
    config: GatewayConfig,
    recorder: _Recorder,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dropped detail is stored on the usage row and read back by organization members, so the
    resolver's message, which can name provider config, goes to the log only.
    """
    leaked = "api_base https://internal-proxy.corp:8443 refused"

    def resolve(
        config: GatewayConfig, selector: str, user_id: str | None = None, *, workspace_id: uuid.UUID | None = None
    ) -> ResolvedProvider:
        if selector == "anthropic:claude-haiku-4-5":
            raise ValueError(leaked)
        return resolve_provider_selector(config, selector, user_id, workspace_id=workspace_id)

    monkeypatch.setattr("gateway.services.routing.decide.resolve_provider_selector", resolve)
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        ordering = await decide_ordering(
            config,
            _spec("openai:gpt-5-mini", "anthropic:claude-haiku-4-5"),
            policy_name="smart",
            user_id="u",
            allowlist=None,
            signal=_signal(),
        )
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert ordering is not None
    assert [(item.selector, item.reason, item.detail) for item in ordering.dropped] == [
        ("anthropic:claude-haiku-4-5", "unresolvable", "could not be resolved to a provider")
    ]
    messages = [record.getMessage() for record in caplog.records]
    assert "Router pool: 'anthropic:claude-haiku-4-5' does not resolve (ValueError)" in messages
    assert not any(leaked in message for message in messages)


@pytest.mark.asyncio
async def test_nothing_usable_declines_rather_than_asking(config: GatewayConfig, recorder: _Recorder) -> None:
    ordering = await decide_ordering(
        config,
        _spec("openai:gpt-5-mini", "openai:gpt-5", default="openai:gpt-5"),
        policy_name="smart",
        user_id="u",
        allowlist=["anthropic:*"],
        signal=_signal(),
    )
    assert ordering is not None
    assert ordering.selectors == []
    assert recorder.seen is None
    assert ordering.rationale == "no candidate in the pool is usable by this caller"
    assert {item.reason for item in ordering.dropped} == {"not_allowed"}


@pytest.mark.asyncio
async def test_a_backend_that_raises_declines_rather_than_failing_the_request(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:

    class _Broken:
        async def rank(self, ctx: RoutingContext) -> RoutingDecision:
            raise RuntimeError("the backend is on fire")

    monkeypatch.setattr("gateway.services.routing.decide.get_router_backend", lambda name: _Broken())

    ordering = await decide_ordering(
        config, _spec(), policy_name="smart", user_id="u", allowlist=None, signal=_signal()
    )

    assert ordering is not None
    assert ordering.selectors == []
    assert "RuntimeError" in ordering.rationale


@pytest.mark.asyncio
async def test_a_backend_that_hangs_declines_at_the_deadline(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    class _Hangs:
        async def rank(self, ctx: RoutingContext) -> RoutingDecision:
            await asyncio.sleep(60)
            raise AssertionError("should have been cancelled")

    monkeypatch.setattr("gateway.services.routing.decide.get_router_backend", lambda name: _Hangs())
    monkeypatch.setattr("gateway.services.routing.decide.ROUTER_DEADLINE_SECONDS", 0.05)

    ordering = await decide_ordering(
        config, _spec(), policy_name="smart", user_id="u", allowlist=None, signal=_signal()
    )

    assert ordering is not None
    assert ordering.selectors == []
    assert "TimeoutError" in ordering.rationale


@pytest.mark.asyncio
async def test_the_request_identity_reaches_the_backend(config: GatewayConfig, recorder: _Recorder) -> None:
    await decide_ordering(
        config,
        _spec(),
        policy_name="smart",
        user_id="user-7",
        allowlist=None,
        signal=_signal(conversation_id="conv-1"),
    )
    seen = recorder.seen
    assert seen is not None
    assert seen.user_id == "user-7"
    assert seen.default_model == "openai:gpt-5"


@pytest.mark.asyncio
async def test_cheapest_estimates_only_allowed_candidates_on_each_request(config: GatewayConfig) -> None:
    pool = ["openai:a", "openai:b", "openai:c", "openai:d"]
    spec = _spec(*pool, "openai:denied", default=pool[1], backend=" CHEAPEST ")
    costs: dict[str, Decimal | None] = {}

    async def estimate(candidates: list[tuple[str, str]]) -> dict[str, Decimal | None]:
        assert candidates == [("openai", name) for name in "abcd"]
        return costs

    async def order() -> list[str]:
        ordering = await decide_ordering(
            config,
            spec,
            policy_name="cheap",
            user_id="u",
            allowlist=pool,
            signal=_signal(),
            estimate_candidates=estimate,
        )
        assert ordering is not None
        return ordering.selectors

    assert await order() == pool
    costs.update({"openai:a": None, "openai:b": Decimal(2), "openai:c": Decimal(0), "openai:d": Decimal(2)})
    assert await order() == ["openai:c", "openai:b", "openai:d", "openai:a"]
    costs["openai:c"] = Decimal(3)
    assert await order() == ["openai:b", "openai:d", "openai:c", "openai:a"]


@pytest.mark.asyncio
async def test_cheapest_declines_when_estimation_fails(config: GatewayConfig) -> None:
    async def unavailable(candidates: list[tuple[str, str]]) -> dict[str, Decimal | None]:
        raise RuntimeError("pricing unavailable")

    ordering = await decide_ordering(
        config,
        _spec(backend="cheapest"),
        policy_name="cheap",
        user_id="u",
        allowlist=None,
        signal=_signal(),
        estimate_candidates=unavailable,
    )
    assert ordering is not None and ordering.selectors == []
    assert "RuntimeError" in ordering.rationale


def test_cheapest_explain_keeps_declared_order_without_a_request(config: GatewayConfig) -> None:
    spec = _spec(backend="cheapest")
    ordering, shares = explain_router_ordering(config, spec)
    assert ordering is not None and ordering.selectors == spec.router_candidates
    assert shares == []
