"""Unit tests for the router step: schema rules for a router entry, and the
decision layer that turns a policy plus a request into an ordering.

The decision layer is where a router can go wrong in ways the compiler cannot see:
handing a backend candidates the caller may not use, asking a backend that does not
exist, or asking at all when the caller said not to.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable, Iterator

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
from gateway.services.routing.decide import RoutingSignal, decide_ordering


@pytest.fixture
def router_warnings(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Callable[[], list[str]]]:
    """Call the returned function to read the router warnings logged so far.

    Two pieces of plumbing: the ``gateway`` logger does not propagate
    (``log_config`` sets ``propagate=False``), so caplog's handler is attached to it
    directly rather than to root; and the once-per-process warned set is reset so an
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


# -- schema ----------------------------------------------------------------


def test_a_router_entry_requires_candidates() -> None:
    # Without a pool there is nothing to route among, and an operator who wrote it
    # believes they configured routing.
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
    # An operator who lists only the cheap models still gets the strong one as the
    # cascade's tail, because that is what serves when the router declines.
    spec = _spec("openai:gpt-5-nano", "openai:gpt-5-mini", default="openai:gpt-5")
    assert spec.router_candidates == ["openai:gpt-5-nano", "openai:gpt-5-mini", "openai:gpt-5"]
    # ...and is not duplicated when it was listed.
    listed = _spec("openai:gpt-5-mini", "openai:gpt-5", default="openai:gpt-5")
    assert listed.router_candidates == ["openai:gpt-5-mini", "openai:gpt-5"]


def test_the_candidate_cap_counts_the_whole_routed_pool() -> None:
    # The walker cascades through the ranking, so the pool counts against the cap
    # rather than one head candidate.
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
    # static_selectors feeds startup and write-time checks (resolvable, not an
    # alias or another policy), so the candidates have to appear in it.
    assert "anthropic:claude-haiku-4-5" in spec.static_selectors()


# -- backend resolution ----------------------------------------------------


def test_an_unknown_backend_resolves_to_none_rather_than_raising() -> None:
    # A build without the named backend must serve the policy's default target, not
    # fail every request through it.
    clear_router_backend_cache()
    assert get_router_backend("cheapest") is None


@pytest.mark.asyncio
async def test_an_unknown_backend_warns_once_per_policy(
    config: GatewayConfig, router_warnings: Callable[[], list[str]]
) -> None:
    """The one "no ordering" case that is a misconfiguration gets one log line.

    Once, because the condition is static config and the policy compiles on every
    request through it. Per policy, because the policy name is what makes the
    warning actionable, and suppressing per backend name alone would hide a second
    broken policy behind the first.
    """
    unknown = _spec(backend="cheapest")
    for _ in range(3):
        ordering = await decide_ordering(
            config, unknown, policy_name="first", user_id="u", allowlist=None, signal=_signal()
        )
    assert ordering is None
    warnings = router_warnings()
    assert len(warnings) == 1
    assert "first" in warnings[0]
    assert "cheapest" in warnings[0]
    # It names what will serve instead, which is the question an operator has next.
    assert "openai:gpt-5" in warnings[0]

    await decide_ordering(config, unknown, policy_name="second", user_id="u", allowlist=None, signal=_signal())
    assert len(router_warnings()) == 2


@pytest.mark.asyncio
async def test_a_decline_is_not_warned_about(
    config: GatewayConfig, recorder: _Recorder, router_warnings: Callable[[], list[str]]
) -> None:
    # An opted-out caller is normal operation, and warning on it would log a line
    # for every request that opts out.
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
    unknown = _spec(backend="cheapest")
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


# -- the decision layer ----------------------------------------------------


class _Recorder:
    """A backend that records what it was asked and ranks the pool as given."""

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
    # `explain` and the model catalog have no prompt to route on.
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
    # Not asked at all.
    assert recorder.seen is None


@pytest.mark.asyncio
async def test_the_pool_is_filtered_before_the_backend_sees_it(config: GatewayConfig, recorder: _Recorder) -> None:
    # A router that picked a forbidden model would have its choice dropped by the
    # compiler and serve something else, which reads as the router misbehaving.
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
    # Reported with the ordering, because a candidate refused here never reaches
    # the compiler and would otherwise leave no trace in the plan.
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
    """The dropped detail is stored on the usage row and read back by organization
    members, so the resolver's message, which can name provider config, goes to the
    log only.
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
    # A decline keeps the reason it has nothing to rank, which is what the usage
    # row records as why the policy's default target served.
    assert ordering.rationale == "no candidate in the pool is usable by this caller"
    assert {item.reason for item in ordering.dropped} == {"not_allowed"}


@pytest.mark.asyncio
async def test_a_backend_that_raises_declines_rather_than_failing_the_request(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A router is an optimization, so it can never be why a request fails.

    The guard lives here: one place that covers every backend and every failure
    rather than the ones each backend thought of. Declining serves the default
    target, not an error.
    """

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
    """A ranking that has not answered in time is not worth the caller's latency."""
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
