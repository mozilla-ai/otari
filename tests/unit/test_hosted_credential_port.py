"""Unit tests for the ``ModelProviderPort`` call on the standalone dispatch path.

``resolve_dispatch_provider`` asks the port to serve a candidate the credential
ladder could not (otari#757). What these tests pin down is the precedence and the
plain build:

- a build with no overlay (the container's own binding) leaves every
  credentialed candidate exactly as the ladder left it, and refuses one it did not
  credential before any-llm could read the provider's own environment variable;
- a candidate the ladder credentialed never reaches the port at all, whether the
  key came from ``config.yml``, a stored instance or an organization-scoped key;
  the provider's own SDK environment variable counts only under a ``providers:``
  entry;
- an overlay-bound adapter *is* reached, and its credential re-keys the dispatch
  onto ``response_provider``;
- ``HostedAccessDeniedError`` becomes a 403 that names no adapter, and refunds;
- an adapter naming an upstream any-llm does not implement becomes a 502;
- a candidate the port served is deployment-paid: ``BillingPort`` gates it
  before dispatch and arms the charge settlement makes, and no other candidate
  ever reaches ``BillingPort``.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from any_llm import LLMProvider
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from _unavailable_model_support import reporter_with_null_listener
from gateway.api.routes import _pipeline as pipeline
from gateway.api.routes import chat, messages, responses
from gateway.api.routes._attempts import CandidateCannotServe, walk_attempts
from gateway.container import build_container
from gateway.core.config import GatewayConfig
from gateway.core.error_codes import (
    ERROR_CODE_HEADER,
    INSUFFICIENT_FUNDS,
    PROVIDER_FILTERED,
    PROVIDER_NOT_CONFIGURED,
    RefusalException,
)
from gateway.core.settings.routing import AutomaticRouting
from gateway.log_config import logger as gateway_logger
from gateway.models.pricing import ModelPricing
from gateway.ports.billing_port import (
    NO_TOOLS,
    BilledModel,
    BillingPort,
    FileAllowance,
    InsufficientFundsError,
    ToolUse,
)
from gateway.ports.model_provider_port import (
    NO_ORGANIZATION,
    HostedAccessDeniedError,
    HostedCredential,
    HostedModels,
    ModelProviderPort,
)
from gateway.services.budgets import EstimateInputs, ReservationHandle
from gateway.services.inference import DeploymentCharge
from gateway.services.provider_kwargs import (
    ResolvedProvider,
    configure_hosted_names,
    reaches_organization_key,
    resolve_provider_selector,
)
from gateway.services.providers import ProviderFilterRefusal, WorkspaceProviderFilteredError
from gateway.services.routing import AutomaticRouter, CompiledPlan
from gateway.types.attempt import Attempt

ORGANIZATION_ID = uuid.UUID("11111111-1111-1111-1111-111111111111")
# A rate for each candidate the top-up prices; the amount it holds is what refuses, not the price.
_PRICING = ModelPricing(model_key="openai:gpt-4o", input_price_per_million=1.0, output_price_per_million=1.0)
WORKSPACE_ID = uuid.UUID("22222222-2222-2222-2222-222222222222")

# Every provider these tests name; cleared so a developer's own shell key cannot
# make `credential_ladder_exhausted` answer False and quietly skip the port.
_PROVIDER_ENV_VARS = (
    "OPENAI_API_KEY",
    "TOGETHER_API_KEY",
    "VLLM_API_KEY",
    "LM_STUDIO_API_KEY",
    "CASCADIA_API_KEY",
    "OTARI_API_KEY",
)


@pytest.fixture(autouse=True)
def _no_ambient_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_pricing_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the unpriced-upstream warning off the session double, which holds no pricing rows."""

    async def _skip(*_args: object) -> None:
        return None

    monkeypatch.setattr(pipeline, "_warn_if_hosted_upstream_is_unpriced", _skip)


class RecordingPort:
    """A stand-in for an overlay-bound adapter, recording what it was asked."""

    def __init__(
        self,
        *,
        credential: HostedCredential | None = None,
        # ``BaseException`` and not ``Exception``: one case here raises
        # ``asyncio.CancelledError``, which the call site must deliberately not
        # catch, and typing this narrowly would make that case unexpressible.
        error: BaseException | None = None,
        roster: HostedModels | BaseException | None = None,
    ) -> None:
        self.credential = credential
        self.error = error
        self.roster = roster
        self.calls: list[dict[str, Any]] = []

    async def resolve_hosted_credential(
        self,
        *,
        organization_id: uuid.UUID,
        workspace_id: uuid.UUID | None,
        provider: str,
        model: str | None,
    ) -> HostedCredential | None:
        self.calls.append(
            {
                "organization_id": organization_id,
                "workspace_id": workspace_id,
                "provider": provider,
                "model": model,
            }
        )
        if self.error is not None:
            raise self.error
        return self.credential

    async def get_hosted_models(self, *, organization_id: uuid.UUID | None) -> HostedModels:
        if isinstance(self.roster, BaseException):
            raise self.roster
        if self.roster is None:
            raise AssertionError("dispatch must not ask for the hosted roster")
        return self.roster


def _plain_build_port() -> ModelProviderPort:
    """The adapter a build with no overlay actually runs, via the composition root."""
    return build_container().resolve(ModelProviderPort, None)


def _plain_build_billing() -> BillingPort:
    """The billing adapter a build with no overlay runs, via the composition root."""
    return build_container().resolve(BillingPort, None)


def _ctx(
    *,
    resolved_provider: ResolvedProvider | None,
    organization_id: uuid.UUID | None = ORGANIZATION_ID,
    workspace_id: uuid.UUID = WORKSPACE_ID,
    plan: Any = None,
    config: GatewayConfig | None = None,
) -> pipeline.RequestContext:
    return pipeline.RequestContext(
        unavailable_model_reporter=reporter_with_null_listener(),
        config=config or GatewayConfig(),
        db=cast(AsyncSession, AsyncMock()),
        uow=cast(Any, AsyncMock()),
        log_writer=cast(Any, object()),
        api_key_id=None,
        user_id="user-1",
        rate_limit_info=None,
        reservation=None,
        started_at=0.0,
        workspace_id=workspace_id,
        resolved_provider=resolved_provider,
        plan=plan,
        organization_id=organization_id,
    )


def _uncredentialed() -> ResolvedProvider:
    """What the ladder produces for a candidate nothing in this gateway serves."""
    resolved = resolve_provider_selector(GatewayConfig(), "openai:gpt-4o")
    assert resolved.kwargs == {}, "guard: this candidate must reach the port uncredentialed"
    return resolved


async def _dispatch(
    ctx: pipeline.RequestContext,
    port: ModelProviderPort,
    *,
    selector: str = "openai:gpt-4o",
    config: GatewayConfig | None = None,
) -> ResolvedProvider:
    return await pipeline.resolve_dispatch_provider(
        ctx,
        config or GatewayConfig(),
        selector,
        adapter=chat._ADAPTER,
        model_provider=port,
        billing=_plain_build_billing(),
    )


# ---------------------------------------------------------------------------
# The plain build behaves exactly as it did
# ---------------------------------------------------------------------------


def _assert_refused_as_unconfigured(
    exc_info: pytest.ExceptionInfo[HTTPException], released: list[object], rejections: list[dict[str, Any]]
) -> None:
    assert exc_info.value.status_code == 424
    assert (exc_info.value.headers or {}).get(ERROR_CODE_HEADER) == PROVIDER_NOT_CONFIGURED
    assert "'openai'" in str(exc_info.value.detail)
    assert len(released) == 1
    assert [(row["status_code"], row["provider"], row["model"]) for row in rejections] == [(424, "openai", "gpt-4o")]


@pytest.mark.asyncio
async def test_plain_build_refuses_an_uncredentialed_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The core adapter answers None, so the candidate is refused rather than sent to any-llm."""
    released, rejections = _capture_settlement(monkeypatch)
    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), _plain_build_port())
    _assert_refused_as_unconfigured(exc_info, released, rejections)


@pytest.mark.asyncio
async def test_plain_build_leaves_a_credentialed_candidate_untouched() -> None:
    config = GatewayConfig(providers={"openai": {"api_key": "sk-from-config"}})
    resolved = resolve_provider_selector(config, "openai:gpt-4o")
    result = await pipeline.resolve_dispatch_provider(
        _ctx(resolved_provider=resolved),
        config,
        "openai:gpt-4o",
        adapter=chat._ADAPTER,
        model_provider=_plain_build_port(),
        billing=_plain_build_billing(),
    )
    assert result is resolved
    assert result.kwargs == {"api_key": "sk-from-config"}


# ---------------------------------------------------------------------------
# BYO precedence: the port is the last rung, never an earlier one
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_config_provider_key_is_not_asked_about() -> None:
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    config = GatewayConfig(providers={"openai": {"api_key": "sk-from-config"}})
    resolved = resolve_provider_selector(config, "openai:gpt-4o")
    result = await pipeline.resolve_dispatch_provider(
        _ctx(resolved_provider=resolved),
        config,
        "openai:gpt-4o",
        adapter=chat._ADAPTER,
        model_provider=port,
        billing=_plain_build_billing(),
    )
    assert result.kwargs == {"api_key": "sk-from-config"}
    assert port.calls == []


@pytest.mark.asyncio
async def test_organization_scoped_key_is_not_asked_about(monkeypatch: pytest.MonkeyPatch) -> None:
    """An organization's own key wins outright: the port is never consulted."""
    monkeypatch.setattr(
        "gateway.services.provider_kwargs.cached_org_provider_kwargs",
        lambda workspace_id, provider: {"api_key": "sk-org-owned"},
    )
    resolved = resolve_provider_selector(GatewayConfig(), "openai:gpt-4o", workspace_id=WORKSPACE_ID)
    assert resolved.kwargs == {"api_key": "sk-org-owned"}
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    result = await _dispatch(_ctx(resolved_provider=resolved), port)
    assert result is resolved
    assert port.calls == []


@pytest.mark.asyncio
async def test_provider_sdk_env_var_alone_does_not_outrank_the_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing declares the provider, so its own variable is no credential and the port serves it."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-environment")
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    result = await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)
    assert result.kwargs == {"api_key": "hosted"}
    assert len(port.calls) == 1


@pytest.mark.asyncio
async def test_provider_sdk_env_var_alone_is_refused_when_the_port_serves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    released, rejections = _capture_settlement(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-environment")
    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), _plain_build_port())
    _assert_refused_as_unconfigured(exc_info, released, rejections)
    assert "sk-from-the-environment" not in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_a_declared_entry_naming_no_key_is_refused_although_its_variable_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The variable serves only an entry that names it, so an entry without a key is refused like no entry."""
    released, rejections = _capture_settlement(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-environment")
    config = GatewayConfig(providers={"openai": {"client_args": {"timeout": 60}}})
    ctx = _ctx(resolved_provider=resolve_provider_selector(config, "openai:gpt-4o"))
    ctx.config = config
    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(ctx, _plain_build_port())
    _assert_refused_as_unconfigured(exc_info, released, rejections)


@pytest.mark.parametrize(
    "selector",
    [
        "ollama:llama3",
        "llamacpp:local",
        "vertexai:gemini-2.5-pro",
        # These four declare a credential env var that any-llm never insists on,
        # so the declaration alone cannot tell them apart from a keyed provider.
        "vllm:my-model",
        "lmstudio:my-model",
        "cascadia:my-model",
        "otari:my-model",
        # Ambient cloud credentials this gateway cannot see: an instance profile
        # or SSO session serves these with nothing configured in otari at all.
        "bedrock:anthropic.claude-sonnet-4-20250514-v1:0",
        "sagemaker:my-endpoint",
    ],
)
@pytest.mark.asyncio
async def test_a_declared_provider_needing_no_credential_is_not_claimed_by_a_fleet(selector: str) -> None:
    """any-llm calls these without a key, so for a declared one an empty kwargs is not a missing one.

    A declared ``ollama:`` serves against a local backend, and a declared
    ``bedrock:`` off an EC2 instance profile. Handing either to a fleet that
    answers it from somewhere else would move working traffic, and self-hosting
    is a first-class path *upstream* of this port (``ports/model_provider_port.py``).
    An undeclared one may be served only by a hosted provider of the same name,
    which the next test pins.
    """
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    instance = selector.split(":")[0]
    # Vertex AI needs a project to build its client, which is configuration, not a credential.
    config = GatewayConfig(providers={instance: {"project": "test-project"} if instance == "vertexai" else {}})
    resolved = resolve_provider_selector(config, selector)
    assert set(resolved.kwargs) <= {"client_args"}
    ctx = _ctx(resolved_provider=resolved)
    ctx.config = config
    result = await _dispatch(ctx, port, selector=selector)
    assert result is resolved


@pytest.mark.asyncio
async def test_a_keyless_provider_is_served_on_the_deployments_own_hosted_provider_of_that_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A keyless hosted provider carries what the bare call lacks, its endpoint, and takes the placeholder key."""
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    port = RecordingPort(
        credential=HostedCredential(api_key=None, api_base="http://vllm.internal:8000/v1", response_provider="vllm")
    )
    resolved = resolve_provider_selector(GatewayConfig(), "vllm:my-model")

    result = await _dispatch(_ctx(resolved_provider=resolved), port, selector="vllm:my-model")

    assert result.deployment_paid is True
    assert result.kwargs == {"api_key": "otari-no-key-required", "api_base": "http://vllm.internal:8000/v1"}


@pytest.mark.asyncio
async def test_a_configured_keyless_provider_keeps_its_own_connection_over_a_hosted_one() -> None:
    """A region is not a credential, but it is the deployment's own configuration of the provider."""
    config = GatewayConfig(providers={"bedrock": {"client_args": {"region_name": "eu-west-1"}}})
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="bedrock"))
    selector = "bedrock:anthropic.claude-3"
    resolved = resolve_provider_selector(config, selector)

    result = await _dispatch(_ctx(resolved_provider=resolved, config=config), port, selector=selector, config=config)

    assert port.calls == []
    assert result.deployment_paid is False
    assert result.kwargs["client_args"]["region_name"] == "eu-west-1"


@pytest.mark.parametrize(
    ("error", "status_code"),
    [(HostedAccessDeniedError("no"), 403), (RuntimeError("down at password=hunter2"), 502), (None, 424)],
)
@pytest.mark.asyncio
async def test_an_undeclared_keyless_provider_the_port_does_not_serve_is_refused(
    error: Exception | None, status_code: int, monkeypatch: pytest.MonkeyPatch, gateway_logs: pytest.LogCaptureFixture
) -> None:
    """Nothing declares it, so it never reaches the deployment's own local server.

    ``None`` is a port that declines, as one does for a model its roster does not switch on.
    """
    _capture_settlement(monkeypatch)
    port = RecordingPort(error=error)
    resolved = resolve_provider_selector(GatewayConfig(), "ollama:llama3")

    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(_ctx(resolved_provider=resolved), port, selector="ollama:llama3")

    assert exc_info.value.status_code == status_code
    assert "hunter2" not in gateway_logs.text


@pytest.mark.parametrize(
    ("provider_config", "label"),
    [
        ({"client_args": {"timeout": 60}}, "transport tuning only"),
        ({"api_key": None}, "a key written with no value"),
        ({"api_key": ""}, "an empty key"),
        ({"client_args": {"timeout": 60}, "api_key": None}, "both"),
    ],
)
@pytest.mark.asyncio
async def test_an_instance_with_no_usable_credential_still_reaches_the_port(
    provider_config: dict[str, Any], label: str
) -> None:
    """A described instance is not a credentialed one.

    ``get_provider_kwargs`` returns a non-empty dict for each of these, so testing
    the dict for emptiness would report the ladder as having answered when it
    found a provider entry and no way to call it. any-llm would then fail its own
    missing-key check on a candidate this build could have served.
    """
    config = GatewayConfig(providers={"openai": provider_config})
    resolved = resolve_provider_selector(config, "openai:gpt-4o")
    assert resolved.kwargs, f"guard: {label} must resolve a non-empty kwargs dict"
    port = RecordingPort(credential=HostedCredential(api_key="hosted-key", api_base=None, response_provider="openai"))

    result = await pipeline.resolve_dispatch_provider(
        _ctx(resolved_provider=resolved),
        config,
        "openai:gpt-4o",
        adapter=chat._ADAPTER,
        model_provider=port,
        billing=_plain_build_billing(),
    )

    assert len(port.calls) == 1, f"the port was not asked despite {label}"
    assert result.kwargs == {"api_key": "hosted-key"}


@pytest.mark.asyncio
async def test_client_args_alone_does_not_shadow_a_real_key() -> None:
    """The converse: transport tuning beside a real key is still a credentialed rung."""
    config = GatewayConfig(providers={"openai": {"api_key": "sk-real", "client_args": {"timeout": 60}}})
    resolved = resolve_provider_selector(config, "openai:gpt-4o")
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))

    result = await pipeline.resolve_dispatch_provider(
        _ctx(resolved_provider=resolved),
        config,
        "openai:gpt-4o",
        adapter=chat._ADAPTER,
        model_provider=port,
        billing=_plain_build_billing(),
    )

    assert port.calls == []
    assert result.kwargs["api_key"] == "sk-real"


@pytest.mark.asyncio
async def test_request_without_an_organization_is_asked_as_one_no_restriction_names() -> None:
    """Served on what is restricted to no organization, so the port is asked for exactly that."""
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    ctx = _ctx(resolved_provider=_uncredentialed(), organization_id=None)

    result = await _dispatch(ctx, port)

    assert [call["organization_id"] for call in port.calls] == [NO_ORGANIZATION]
    assert result.kwargs["api_key"] == "hosted"
    assert result.deployment_paid is True


@pytest.mark.asyncio
async def test_a_named_hosted_provider_is_dispatched_as_its_implementation_under_its_name() -> None:
    """``response_provider`` keys usage and pricing; ``implementation`` picks the SDK that calls it."""
    configure_hosted_names({"openai-eu": "openai"}.get)
    try:
        resolved = resolve_provider_selector(GatewayConfig(), "openai-eu:gpt-4o")
        port = RecordingPort(
            credential=HostedCredential(
                api_key="hosted",
                api_base="https://eu.test/v1",
                response_provider="openai-eu",
                implementation="openai",
            )
        )

        result = await _dispatch(_ctx(resolved_provider=resolved), port, selector="openai-eu:gpt-4o")
    finally:
        configure_hosted_names(None)

    assert [call["provider"] for call in port.calls] == ["openai-eu"]
    assert (result.instance, result.provider, result.model) == ("openai-eu", LLMProvider.OPENAI, "gpt-4o")
    assert result.kwargs == {"api_key": "hosted", "api_base": "https://eu.test/v1"}


@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_count", [1, 2])
async def test_a_walk_asks_for_each_candidate_only_when_it_reaches_it(candidate_count: int) -> None:
    """A routed chain dispatches from the plan's own kwargs, so the port is asked per candidate, as it is sent."""

    class _Plan:
        attempts = (_uncredentialed(),) * candidate_count
        automatic = (
            AutomaticRouter()
            .rank(
                CompiledPlan(
                    policy_name="p",
                    attempts=[
                        Attempt(1, "openai", LLMProvider.OPENAI, "gpt-4o", {}),
                        Attempt(2, "together", LLMProvider.TOGETHER, "gpt-4o", {}),
                    ],
                ),
                settings=AutomaticRouting(),
                costs={},
                scope="",
                anchor="",
                region=None,
                mode="chat:completion",
            )
            .automatic
            if candidate_count == 1
            else None
        )

    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    ctx = _ctx(resolved_provider=_uncredentialed(), plan=_Plan())
    result = await _dispatch(ctx, port)
    assert result.kwargs == {}
    assert port.calls == []
    assert ctx.credential_candidate is not None

    served = await ctx.credential_candidate(
        Attempt(position=2, instance="openai", provider=LLMProvider.OPENAI, model="gpt-4o")
    )

    assert [call["model"] for call in port.calls] == ["gpt-4o"]
    assert (served.instance, served.kwargs, served.deployment_paid) == ("openai", {"api_key": "hosted"}, True)
    assert ctx.deployment_charge is not None


@pytest.mark.asyncio
async def test_a_walk_candidate_the_port_does_not_serve_is_left_to_be_passed_over() -> None:
    class _Plan:
        attempts = (_uncredentialed(), _uncredentialed())

    ctx = _ctx(resolved_provider=_uncredentialed(), plan=_Plan())
    await _dispatch(ctx, RecordingPort())
    assert ctx.credential_candidate is not None
    candidate = Attempt(position=1, instance="openai", provider=LLMProvider.OPENAI, model="gpt-4o")

    assert await ctx.credential_candidate(candidate) is candidate
    assert ctx.deployment_charge is None


# ---------------------------------------------------------------------------
# An overlay-bound adapter is reached
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_overlay_adapter_serves_the_candidate() -> None:
    port = RecordingPort(
        credential=HostedCredential(
            api_key="hosted-key",
            api_base="https://fleet.example/v1",
            response_provider="together",
        )
    )
    result = await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)

    assert port.calls == [
        {
            "organization_id": ORGANIZATION_ID,
            "workspace_id": WORKSPACE_ID,
            "provider": "openai",
            "model": "gpt-4o",
        }
    ]
    # Re-keyed onto the upstream that actually serves, which is what usage and
    # telemetry name; the caller's model is untouched.
    assert result.instance == "together"
    assert result.provider is LLMProvider.TOGETHER
    assert result.model == "gpt-4o"
    assert result.dispatch_model == "together:gpt-4o"
    assert result.kwargs == {"api_key": "hosted-key", "api_base": "https://fleet.example/v1"}


@pytest.mark.asyncio
async def test_overlay_adapter_without_an_api_base_omits_it() -> None:
    port = RecordingPort(credential=HostedCredential(api_key="hosted-key", api_base=None, response_provider="openai"))
    result = await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)
    assert result.kwargs == {"api_key": "hosted-key"}
    assert result.instance == "openai"


@pytest.mark.asyncio
async def test_overlay_adapter_answering_none_refuses_the_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """An overlay whose own credential is absent or disabled answers as the core does."""
    released, rejections = _capture_settlement(monkeypatch)
    port = RecordingPort(credential=None)
    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)
    assert len(port.calls) == 1
    _assert_refused_as_unconfigured(exc_info, released, rejections)


@pytest.mark.asyncio
async def test_alias_relabeling_survives_a_hosted_credential() -> None:
    """The caller's display name is the alias, not whichever upstream served it."""
    config = GatewayConfig(aliases={"fast": "openai:gpt-4o"})
    resolved = resolve_provider_selector(config, "fast")
    assert resolved.alias == "fast"
    port = RecordingPort(credential=HostedCredential(api_key="hosted-key", api_base=None, response_provider="together"))
    result = await pipeline.resolve_dispatch_provider(
        _ctx(resolved_provider=resolved),
        config,
        "fast",
        adapter=chat._ADAPTER,
        model_provider=port,
        billing=_plain_build_billing(),
    )
    assert result.alias == "fast"
    assert result.instance == "together"


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _capture_settlement(monkeypatch: pytest.MonkeyPatch) -> tuple[list[object], list[dict[str, Any]]]:
    """Record the refund and the activity-log row a refusal owes, without a database."""
    released: list[object] = []
    rejections: list[dict[str, Any]] = []

    async def _record_release(ctx: pipeline.RequestContext) -> None:
        released.append(ctx)

    async def _record_rejection(**kwargs: Any) -> None:
        rejections.append(kwargs)

    monkeypatch.setattr(pipeline, "release_reservation", _record_release)
    monkeypatch.setattr(pipeline, "log_gateway_rejection", _record_rejection)
    return released, rejections


@pytest.mark.asyncio
async def test_access_denied_becomes_a_403_that_names_no_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    released, rejections = _capture_settlement(monkeypatch)
    port = RecordingPort(
        error=HostedAccessDeniedError(
            "AcmeHostedAdapter: organization is not entitled to together",
            workspace_id=WORKSPACE_ID,
        )
    )

    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)

    assert exc_info.value.status_code == 403
    detail = str(exc_info.value.detail)
    assert "openai:gpt-4o" in detail
    assert "AcmeHostedAdapter" not in detail
    # The hold taken by the preamble is refunded before the refusal surfaces,
    # and the drop is countable in the activity log rather than invisible.
    assert len(released) == 1
    assert [row["status_code"] for row in rejections] == [403]
    assert rejections[0]["provider"] == "openai"
    assert rejections[0]["detail"] == detail


@pytest.mark.asyncio
async def test_a_refused_catalog_offering_ranks_last_for_that_caller() -> None:
    """Automatic routing stops leading with an offering the port refuses this caller."""
    router = AutomaticRouter()
    refused = Attempt(1, "openai", LLMProvider.OPENAI, "gpt-4o", {})
    other = Attempt(2, "together", LLMProvider.TOGETHER, "gpt-4o", {"api_key": "together-key"})
    ranking: dict[str, Any] = {
        "settings": AutomaticRouting(),
        "costs": {"openai:gpt-4o": Decimal("0.01"), "together:gpt-4o": Decimal("0.02")},
        "scope": "workspace:user:key:chat",
        "anchor": "",
        "region": None,
        "mode": "chat:completion",
    }
    plan = router.rank(CompiledPlan(policy_name="acme/gpt-4o", attempts=[refused, other]), **ranking)
    assert plan.head.instance == "openai"
    port = RecordingPort(error=HostedAccessDeniedError("AcmeHostedAdapter: not entitled", workspace_id=WORKSPACE_ID))
    serve = pipeline._hosted_candidate(
        _ctx(resolved_provider=None, plan=plan), port=port, billing=_plain_build_billing()
    )

    with pytest.raises(CandidateCannotServe):
        await serve(plan.head)

    again = router.rank(CompiledPlan(policy_name="acme/gpt-4o", attempts=[refused, other]), **ranking)
    assert again.head.instance == "together"


def _plan_with_two_candidates() -> CompiledPlan:
    return CompiledPlan(
        "acme/gpt-4o",
        [
            Attempt(1, "openai", LLMProvider.OPENAI, "gpt-4o", {}),
            Attempt(2, "together", LLMProvider.TOGETHER, "gpt-4o", {}),
        ],
    )


@pytest.mark.asyncio
async def test_a_candidate_the_top_up_refuses_leaves_the_hold_to_the_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    """A top-up that refuses ends the candidate, and this function leaves the hold and the row to the walk.

    A hosted candidate priced above the room its budgets have left is refused by ``_grow_reservation`` before the
    funding gate and before dispatch. That refusal is a ``RefusalException``, which the walker answers as terminal
    and releases the hold for, so nothing is released or recorded here: doing either refunds a hold that is already
    going back, and writes a second drop row for a caller who saw one refusal.
    """
    released, rejections = _capture_settlement(monkeypatch)

    async def _refuse(*_args: object, **_kwargs: object) -> None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, pipeline.budget_exhausted_mid_failover_detail())

    async def _never(**_kwargs: object) -> None:
        raise AssertionError("a refused top-up must not reach the funding gate")

    monkeypatch.setattr(pipeline, "_grow_reservation", _refuse)
    monkeypatch.setattr(pipeline, "admit_deployment_paid", _never)
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    plan = _plan_with_two_candidates()
    serve = pipeline._hosted_candidate(
        _ctx(resolved_provider=None, plan=plan), port=port, billing=_plain_build_billing()
    )

    with pytest.raises(HTTPException) as refused:
        await serve(plan.head)

    assert refused.value.status_code == status.HTTP_403_FORBIDDEN
    assert str(refused.value.detail) == pipeline.budget_exhausted_mid_failover_detail()
    # The top-up already answers with a RefusalException, which the walker answers as terminal, so this function
    # releases nothing and records nothing: the walk's own release is the only one, and its row the only one.
    assert released == []
    assert rejections == []


@pytest.mark.asyncio
async def test_a_candidate_in_a_budget_with_no_room_is_refused_and_leaves_the_hold_to_the_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real top-up against a budget with no room left, rather than a stand-in for its refusal.

    The hold a request took at admission is the walk's to release when the top-up refuses; here it is left alone.
    """
    released, _ = _capture_settlement(monkeypatch)
    held = ReservationHandle(
        user_id="user-1",
        estimate=Decimal("0.01"),
        reserved=True,
        strategy="for_update",
        scope_ceilings=(),
        reservation_id="reservation-1",
    )

    async def _price(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(pricing=_PRICING)

    async def _no_room(*_args: object, **_kwargs: object) -> None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Budget exceeded")

    monkeypatch.setattr(pipeline, "get_request_prices", lambda *_args, **_kwargs: SimpleNamespace(resolve=_price))
    monkeypatch.setattr(pipeline, "increase_reservation", _no_room)
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    plan = _plan_with_two_candidates()
    ctx = _ctx(resolved_provider=None, plan=plan)
    ctx.reservation = held
    ctx.estimate_inputs = EstimateInputs(prompt_chars=400, max_output_tokens=100, default_output_tokens=100)
    serve = pipeline._hosted_candidate(ctx, port=port, billing=_plain_build_billing())

    with pytest.raises(HTTPException) as refused:
        await serve(plan.head)

    assert refused.value.status_code == status.HTTP_403_FORBIDDEN
    assert str(refused.value.detail) == pipeline.budget_exhausted_mid_failover_detail()
    assert released == []


@pytest.mark.asyncio
async def test_a_walk_whose_candidate_budget_refuses_it_stops_without_serving_or_releasing_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A budget that refuses a candidate's top-up ends the chain, and the hold goes back exactly once.

    ``_grow_reservation`` answers a refusal with a ``RefusalException``, which the walker already treats as terminal:
    it stops the chain, and answers it to the caller with nothing else held. Releasing or recording here as well
    refunds a hold the walk's own release refunds, and writes the drop twice for a caller who saw one refusal.

    Only the first candidate's top-up is refused, so the second one's room is real: a refusal answered as a skip
    serves the second candidate instead of stopping, which is what this pins.
    """
    released, rejections = _capture_settlement(monkeypatch)
    dispatched: list[int] = []

    async def _price(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(pricing=_PRICING)

    top_ups: list[int] = []

    async def _no_room(*_args: object, **_kwargs: object) -> None:
        top_ups.append(len(top_ups) + 1)
        if len(top_ups) == 1:
            # The refusal ``_grow_reservation`` raises, with the budget gate's code. Only this first candidate's
            # room is gone; the second candidate's top-up is admitted, so a walk that reads the refusal as a skip
            # sends that candidate and answers 200 instead of 403.
            raise RefusalException(
                status.HTTP_403_FORBIDDEN, "Budget exceeded", headers={ERROR_CODE_HEADER: "budget_exceeded"}
            )

    async def _run(attempt: Attempt, _kwargs: object, _mark: object) -> str:
        dispatched.append(attempt.position)
        return "ok"

    monkeypatch.setattr(pipeline, "get_request_prices", lambda *_args, **_kwargs: SimpleNamespace(resolve=_price))
    monkeypatch.setattr(pipeline, "increase_reservation", _no_room)
    port = RecordingPort(credential=HostedCredential(api_key="hosted", api_base=None, response_provider="openai"))
    plan = _plan_with_two_candidates()
    ctx = _ctx(resolved_provider=None, plan=plan)
    ctx.reservation = ReservationHandle(
        user_id="user-1", estimate=Decimal("0.01"), reserved=True, strategy="for_update", scope_ceilings=()
    )
    ctx.estimate_inputs = EstimateInputs(prompt_chars=400, max_output_tokens=100, default_output_tokens=100)
    serve = pipeline._hosted_candidate(ctx, port=port, billing=_plain_build_billing())

    with pytest.raises(HTTPException) as refused:
        await walk_attempts(
            attempts=plan.attempts,
            base_request_fields={"messages": [{"role": "user", "content": "hi"}]},
            run_attempt=_run,
            max_tool_iterations=10,
            policy_name=plan.policy_name,
            credential_attempt=serve,
        )

    assert refused.value.status_code == status.HTTP_403_FORBIDDEN
    assert str(refused.value.detail) == pipeline.budget_exhausted_mid_failover_detail()
    # The top-up's own code survived the walk, so the answer is the refusal it raised rather than a skip.
    assert (refused.value.headers or {}).get(ERROR_CODE_HEADER) == "budget_exceeded"
    # The refusal ended the chain, so the second candidate, whose own top-up would have been admitted, was never sent.
    assert dispatched == []
    assert released == []
    assert rejections == []


@pytest.mark.asyncio
async def test_a_refused_alias_does_not_spell_its_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """An alias hides its target, and a refusal is not an exception to that."""
    _capture_settlement(monkeypatch)
    config = GatewayConfig(aliases={"fast": "openai:gpt-4o"})
    resolved = resolve_provider_selector(config, "fast")
    port = RecordingPort(error=HostedAccessDeniedError("AcmeHostedAdapter: not entitled"))

    with pytest.raises(HTTPException) as exc_info:
        await pipeline.resolve_dispatch_provider(
            _ctx(resolved_provider=resolved),
            config,
            "fast",
            adapter=chat._ADAPTER,
            model_provider=port,
            billing=_plain_build_billing(),
        )

    detail = str(exc_info.value.detail)
    assert "fast" in detail
    assert "openai:gpt-4o" not in detail


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("adapter blew up"),
        TimeoutError("upstream credential service timed out"),
        ValueError("malformed adapter response"),
    ],
)
@pytest.mark.asyncio
async def test_an_adapter_failure_refunds_and_becomes_a_502(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Any failure but the port's own refusal still owes the reservation back.

    An overlay adapter resolving credentials over the network fails the ordinary
    ways: a timeout, a connection reset, a database error. `resolve_dispatch_provider`
    is called outside any `try` that would catch one (`chat.py`, `responses.py`, and
    the non-streaming half of `messages.py`; the streaming half's `try` catches
    `HTTPException` alone), and `gateway.main` registers handlers only for
    `TenancyError` and `RequestValidationError`, so nothing above this refunds. The
    hold the preamble took would sit in `users.reserved` until the budget resets.
    """
    released, rejections = _capture_settlement(monkeypatch)
    port = RecordingPort(error=failure)

    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)

    assert exc_info.value.status_code == 502
    assert pipeline.HOSTED_CREDENTIAL_UNUSABLE_DETAIL in str(exc_info.value.detail)
    # Non-leaky: the adapter's own wording never reaches the caller.
    assert str(failure) not in str(exc_info.value.detail)
    assert len(released) == 1
    assert [row["status_code"] for row in rejections] == [502]


@pytest.mark.asyncio
async def test_an_adapter_failure_is_logged_by_class_alone(
    monkeypatch: pytest.MonkeyPatch, gateway_logs: pytest.LogCaptureFixture
) -> None:
    """An adapter's message can carry the row it was reading, so neither it nor the traceback is logged."""
    _capture_settlement(monkeypatch)
    port = RecordingPort(error=RuntimeError("credential row sk-live-do-not-log"))

    with pytest.raises(HTTPException):
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)

    [record] = [r for r in gateway_logs.records if "ModelProviderPort failed" in r.getMessage()]
    assert record.getMessage().endswith(": RuntimeError")
    assert record.exc_info is None
    assert "sk-live-do-not-log" not in gateway_logs.text


@pytest.mark.asyncio
async def test_cancellation_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled request stays cancelled: it is not a hosted-inference failure.

    `asyncio.CancelledError` derives from `BaseException`, so the `except Exception`
    guard above lets it through. Turning a disconnect into a 502 would both lie about
    what happened and, worse, mark the task as handled.
    """
    released, _ = _capture_settlement(monkeypatch)
    port = RecordingPort(error=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)

    assert released == []


@pytest.mark.asyncio
async def test_unknown_response_provider_becomes_a_502(monkeypatch: pytest.MonkeyPatch) -> None:
    released, rejections = _capture_settlement(monkeypatch)
    port = RecordingPort(
        credential=HostedCredential(api_key="hosted-key", api_base=None, response_provider="not-a-provider")
    )

    with pytest.raises(HTTPException) as exc_info:
        await _dispatch(_ctx(resolved_provider=_uncredentialed()), port)

    assert exc_info.value.status_code == 502
    assert pipeline.HOSTED_CREDENTIAL_UNUSABLE_DETAIL in str(exc_info.value.detail)
    assert "not-a-provider" not in str(exc_info.value.detail)
    assert len(released) == 1
    assert [row["status_code"] for row in rejections] == [502]


@pytest.mark.parametrize(
    ("port_outcome", "error_code"),
    [
        ({"error": HostedAccessDeniedError("not entitled")}, None),
        (
            {
                "error": WorkspaceProviderFilteredError(
                    "filtered", WORKSPACE_ID, refusal=ProviderFilterRefusal("provider", "blocked", "openai")
                )
            },
            PROVIDER_FILTERED,
        ),
        ({"error": RuntimeError("adapter blew up")}, None),
        ({"credential": HostedCredential(api_key="k", api_base=None, response_provider="tinfoil")}, None),
        ({"credential": HostedCredential(api_key="k", api_base=None, response_provider="not-a-provider")}, None),
    ],
    ids=["denied", "filtered", "adapter-failure", "tinfoil", "unknown-upstream"],
)
@pytest.mark.asyncio
async def test_a_refusal_row_names_the_end_user_and_its_code(
    monkeypatch: pytest.MonkeyPatch, port_outcome: dict[str, Any], error_code: str | None
) -> None:
    _, rejections = _capture_settlement(monkeypatch)
    ctx = _ctx(resolved_provider=_uncredentialed())
    ctx.upstream_user = "end-user-1"

    with pytest.raises(HTTPException):
        await _dispatch(ctx, RecordingPort(**port_outcome))

    (row,) = rejections
    assert row["safety_identifier"] == "end-user-1"
    assert row.get("error_code") == error_code


# ---------------------------------------------------------------------------
# The fresh-resolution branch reaches the port too
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fresh_resolution_also_reaches_the_port() -> None:
    """``ctx.resolved_provider`` unset (the gate could not parse the selector) still asks."""
    port = RecordingPort(credential=HostedCredential(api_key="hosted-key", api_base=None, response_provider="openai"))
    result = await _dispatch(_ctx(resolved_provider=None), port)
    assert result.kwargs == {"api_key": "hosted-key"}
    assert len(port.calls) == 1


@pytest.mark.asyncio
async def test_the_plain_build_serves_no_hosted_provider() -> None:
    assert await _plain_build_port().get_hosted_models(organization_id=ORGANIZATION_ID) == {}


# ---------------------------------------------------------------------------
# Deployment-paid: the funding gate before dispatch
# ---------------------------------------------------------------------------


class RecordingBilling:
    """A stand-in for an overlay's billing adapter, recording what it was asked."""

    def __init__(self, *, refuse: BaseException | None = None, charge_error: Exception | None = None) -> None:
        self.refuse = refuse
        self.charge_error = charge_error
        self.calls: list[tuple[Any, ...]] = []
        self.billed: list[BilledModel | None] = []

    async def apply_due_credit(self, *, organization_id: uuid.UUID) -> None:
        self.calls.append(("apply_due_credit", organization_id))

    async def require_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
        api_key_id: str | None = None,
    ) -> None:
        self.calls.append(("require_funds_on_deposit", organization_id))
        self.billed.append(billed)
        if self.refuse is not None:
            raise self.refuse

    async def has_funds_on_deposit(
        self,
        *,
        organization_id: uuid.UUID,
        billed: BilledModel | None,
        tools: frozenset[str],
        actor_user_id: uuid.UUID | None,
    ) -> bool:
        raise AssertionError("the completion path reads funds through its gate")

    async def concurrency_limit(
        self, *, organization_id: uuid.UUID, billed: BilledModel, actor_user_id: uuid.UUID | None
    ) -> int | None:
        return None

    async def file_allowance(self, *, organization_id: uuid.UUID, actor_user_id: uuid.UUID) -> FileAllowance | None:
        return None

    async def hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        raise AssertionError("the completion path places no holds")

    async def release_hold(self, *, organization_id: uuid.UUID, amount: Decimal, hold_id: str) -> None:
        raise AssertionError("the completion path places no holds")

    async def hold_for_call(
        self,
        *,
        organization_id: uuid.UUID,
        amount: Decimal,
        billed: BilledModel,
        actor_user_id: uuid.UUID | None,
        api_key_id: str | None,
        lasts: timedelta,
        hold_id: str,
    ) -> Decimal:
        raise AssertionError("the completion path places no holds")

    async def charge(
        self,
        *,
        organization_id: uuid.UUID,
        amount: Decimal,
        billed: BilledModel | None,
        tools: Mapping[str, ToolUse],
        description: str | None = None,
        actor_user_id: uuid.UUID | None = None,
        api_key_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        self.calls.append(("charge", organization_id, amount, description, actor_user_id, api_key_id))
        self.billed.append(billed)
        if self.charge_error is not None:
            raise self.charge_error


def _hosted_port() -> RecordingPort:
    return RecordingPort(credential=HostedCredential(api_key="hosted-key", api_base=None, response_provider="openai"))


async def _dispatch_billed(
    ctx: pipeline.RequestContext,
    port: ModelProviderPort,
    billing: BillingPort,
    *,
    adapter: Any = chat._ADAPTER,
    config: GatewayConfig | None = None,
) -> ResolvedProvider:
    return await pipeline.resolve_dispatch_provider(
        ctx, config or GatewayConfig(), "openai:gpt-4o", adapter=adapter, model_provider=port, billing=billing
    )


@pytest.mark.asyncio
async def test_a_hosted_credential_is_gated_on_funds_and_armed_for_a_charge() -> None:
    billing = RecordingBilling()
    ctx = _ctx(resolved_provider=_uncredentialed())

    result = await _dispatch_billed(ctx, _hosted_port(), cast(BillingPort, billing))

    assert result.deployment_paid is True
    # Any credit owed is granted before the organization's funds are judged.
    assert billing.calls == [
        ("apply_due_credit", ORGANIZATION_ID),
        ("require_funds_on_deposit", ORGANIZATION_ID),
    ]
    assert ctx.deployment_charge is not None
    assert ctx.deployment_charge.organization_id == ORGANIZATION_ID
    assert ctx.deployment_charge.billing is cast(Any, billing)
    # The gate and the charge both learn the model the request is served on.
    served = BilledModel(provider="openai", model="gpt-4o", open_weights=False)
    assert billing.billed == [served]
    assert ctx.deployment_charge.billed == served


@pytest.mark.asyncio
async def test_a_credentialed_candidate_never_reaches_billing() -> None:
    """A config, stored or organization key is paid for by its owner, so nothing is gated or charged."""
    config = GatewayConfig(providers={"openai": {"api_key": "sk-from-config"}})
    billing = RecordingBilling()
    ctx = _ctx(resolved_provider=resolve_provider_selector(config, "openai:gpt-4o"))

    result = await _dispatch_billed(ctx, _hosted_port(), cast(BillingPort, billing), config=config)

    assert result.deployment_paid is False
    assert billing.calls == []
    assert ctx.deployment_charge is None


@pytest.mark.asyncio
async def test_a_candidate_the_port_does_not_serve_never_reaches_billing(monkeypatch: pytest.MonkeyPatch) -> None:
    _capture_settlement(monkeypatch)
    billing = RecordingBilling()
    ctx = _ctx(resolved_provider=_uncredentialed())

    with pytest.raises(HTTPException):
        await _dispatch_billed(ctx, RecordingPort(credential=None), cast(BillingPort, billing))

    assert billing.calls == []
    assert ctx.deployment_charge is None


@pytest.mark.parametrize(
    "adapter", [chat._ADAPTER, messages._ADAPTER, responses._ADAPTER], ids=["chat", "messages", "responses"]
)
@pytest.mark.asyncio
async def test_insufficient_funds_refunds_and_becomes_a_402(monkeypatch: pytest.MonkeyPatch, adapter: Any) -> None:
    released, rejections = _capture_settlement(monkeypatch)
    billing = RecordingBilling(refuse=InsufficientFundsError(Decimal("0")))
    ctx = _ctx(resolved_provider=_uncredentialed())

    with pytest.raises(HTTPException) as exc_info:
        await _dispatch_billed(ctx, _hosted_port(), cast(BillingPort, billing), adapter=adapter)

    refusal = exc_info.value
    detail: Any = refusal.detail
    assert refusal.status_code == 402
    assert (refusal.headers or {}).get(ERROR_CODE_HEADER) == INSUFFICIENT_FUNDS
    message = "Insufficient funds ($0.00) to serve this request."
    if adapter is messages._ADAPTER:
        assert detail == {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    else:
        assert detail == message
    assert len(released) == 1
    assert [(row["status_code"], row["provider"], row["model"]) for row in rejections] == [(402, "openai", "gpt-4o")]
    assert ctx.deployment_charge is None


@pytest.mark.asyncio
async def test_a_billing_failure_refunds_and_becomes_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    released, rejections = _capture_settlement(monkeypatch)
    billing = RecordingBilling(refuse=RuntimeError("wallet database is down"))

    with pytest.raises(HTTPException) as exc_info:
        await _dispatch_billed(_ctx(resolved_provider=_uncredentialed()), _hosted_port(), cast(BillingPort, billing))

    assert exc_info.value.status_code == 503
    assert "wallet" not in str(exc_info.value.detail)
    assert len(released) == 1
    assert [row["status_code"] for row in rejections] == [503]


@pytest.mark.asyncio
async def test_an_admission_that_does_not_commit_becomes_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    """The commit lands any credit admission granted, so a request is not served on one that rolled back."""
    released, rejections = _capture_settlement(monkeypatch)

    async def _commit_failed(_session: object) -> bool:
        return False

    monkeypatch.setattr(pipeline, "release_session", _commit_failed)
    billing = RecordingBilling()
    ctx = _ctx(resolved_provider=_uncredentialed())

    with pytest.raises(HTTPException) as exc_info:
        await _dispatch_billed(ctx, _hosted_port(), cast(BillingPort, billing))

    assert exc_info.value.status_code == 503
    assert len(released) == 1
    assert [row["status_code"] for row in rejections] == [503]
    assert ctx.deployment_charge is None


@pytest.mark.asyncio
async def test_the_plain_build_gates_nothing() -> None:
    """With the core's billing adapter a deployment-paid request is admitted as it always was."""
    ctx = _ctx(resolved_provider=_uncredentialed())
    result = await _dispatch_billed(ctx, _hosted_port(), _plain_build_billing())
    assert result.deployment_paid is True
    assert result.kwargs == {"api_key": "hosted-key"}


# ---------------------------------------------------------------------------
# Deployment-paid: the charge at settlement
# ---------------------------------------------------------------------------


class _SavepointSession:
    """Just enough session for the charge: savepoints, counted by how they ended."""

    def __init__(self) -> None:
        self.released = 0
        self.rolled_back = 0

    @asynccontextmanager
    async def begin_nested(self) -> AsyncIterator[None]:
        try:
            yield
        except BaseException:
            self.rolled_back += 1
            raise
        self.released += 1


@pytest.fixture
def gateway_logs(caplog: pytest.LogCaptureFixture) -> Iterator[pytest.LogCaptureFixture]:
    """The gateway logger does not propagate, so caplog sees it only with its handler attached."""
    gateway_logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="gateway")
    try:
        yield caplog
    finally:
        gateway_logger.removeHandler(caplog.handler)


def _charge(billing: RecordingBilling) -> DeploymentCharge:
    return DeploymentCharge(
        billing=cast(BillingPort, billing),
        organization_id=ORGANIZATION_ID,
        api_key_id="key-1",
        actor_user_id=WORKSPACE_ID,
        request_id="req-1",
        billed=None,
    )


@pytest.mark.asyncio
async def test_a_settled_cost_is_charged_in_a_savepoint() -> None:
    billing = RecordingBilling()
    db = _SavepointSession()

    await pipeline.charge_deployment_paid(
        _charge(billing),
        cast(Any, db),
        Decimal("0.0125"),
        tools=NO_TOOLS,
        provider="openai",
        model="gpt-4o",
        expects_cost=True,
    )

    assert billing.calls == [("charge", ORGANIZATION_ID, Decimal("0.0125"), "openai:gpt-4o", WORKSPACE_ID, "key-1")]
    assert db.released == 1


@pytest.mark.parametrize("cost", [Decimal(0), Decimal("-1")])
@pytest.mark.asyncio
async def test_nothing_is_charged_for_no_cost(cost: Decimal) -> None:
    billing = RecordingBilling()
    await pipeline.charge_deployment_paid(
        _charge(billing),
        cast(Any, _SavepointSession()),
        cost,
        tools=NO_TOOLS,
        provider="openai",
        model="gpt-4o",
        expects_cost=True,
    )
    assert billing.calls == []


@pytest.mark.asyncio
async def test_an_unpriced_settlement_is_not_charged_and_says_so(gateway_logs: pytest.LogCaptureFixture) -> None:
    billing = RecordingBilling()

    await pipeline.charge_deployment_paid(
        _charge(billing),
        cast(Any, _SavepointSession()),
        None,
        tools=NO_TOOLS,
        provider="openai",
        model="gpt-4o",
        expects_cost=True,
    )

    assert billing.calls == []
    warnings = [r.getMessage() for r in gateway_logs.records if r.levelno == logging.WARNING]
    assert any("gpt-4o" in message and "not charged" in message for message in warnings), warnings
    # The provider is left out of the log line; the request id finds the usage row that names it.
    assert all("openai" not in message for message in warnings), warnings


@pytest.mark.asyncio
async def test_a_settlement_owing_nothing_is_not_warned_about(gateway_logs: pytest.LogCaptureFixture) -> None:
    """A provider failure with no usage settles at no cost, which is not a pricing gap."""
    await pipeline.charge_deployment_paid(
        _charge(RecordingBilling()),
        cast(Any, _SavepointSession()),
        None,
        tools=NO_TOOLS,
        provider="openai",
        model="gpt-4o",
        expects_cost=False,
    )
    assert gateway_logs.records == []


@pytest.mark.asyncio
async def test_a_failed_charge_is_logged_and_does_not_raise(gateway_logs: pytest.LogCaptureFixture) -> None:
    billing = RecordingBilling(charge_error=RuntimeError("ledger down"))
    db = _SavepointSession()

    await pipeline.charge_deployment_paid(
        _charge(billing),
        cast(Any, db),
        Decimal("1"),
        tools=NO_TOOLS,
        provider="openai",
        model="gpt-4o",
        expects_cost=True,
    )

    # Its savepoint is rolled back, so nothing it wrote reaches the settlement's commit.
    assert db.rolled_back == 1
    errors = [r.getMessage() for r in gateway_logs.records if r.levelno == logging.ERROR]
    assert any(str(ORGANIZATION_ID) in message and "req-1" in message for message in errors), errors
    assert all("ledger down" not in message for message in errors)


@pytest.mark.asyncio
async def test_a_request_that_is_not_deployment_paid_is_never_charged() -> None:
    db = _SavepointSession()
    await pipeline.charge_deployment_paid(
        None, cast(Any, db), Decimal("1"), tools=NO_TOOLS, provider="openai", model="gpt-4o", expects_cost=True
    )
    assert db.released == 0


def test_an_organization_key_serves_its_provider_first_and_never_a_named_hosted_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The organization's own key comes first for ``openai:*``; ``openai-eu`` is the deployment's endpoint alone."""
    monkeypatch.setattr(
        "gateway.services.provider_kwargs.cached_org_provider_kwargs",
        lambda _workspace_id, provider: {"api_key": "sk-org"} if provider == "openai" else None,
    )
    configure_hosted_names({"openai-eu": "openai"}.get)
    try:
        bare = resolve_provider_selector(GatewayConfig(), "openai:gpt-4o", workspace_id=uuid.uuid4())
        named = resolve_provider_selector(GatewayConfig(), "openai-eu:gpt-4o", workspace_id=uuid.uuid4())
    finally:
        configure_hosted_names(None)

    assert bare.kwargs["api_key"] == "sk-org"
    assert "api_key" not in named.kwargs


def test_only_a_selector_that_names_no_configured_or_named_hosted_provider_reaches_an_organization_key() -> None:
    """An organization key's model restriction applies only where that key could serve."""
    config = GatewayConfig(providers={"groq": {"api_key": "sk-groq"}})
    configure_hosted_names({"openai-eu": "openai"}.get)
    try:
        reached = {name: reaches_organization_key(config, name) for name in ("openai", "groq", "openai-eu")}
    finally:
        configure_hosted_names(None)

    assert reached == {"openai": True, "groq": False, "openai-eu": False}
