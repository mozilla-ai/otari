"""Composition-root container and bootstrap hook.

Covers the mechanism itself: the core defaults every deployment gets, what a
bootstrap may change about them, and how a broken selector is reported. The
end-to-end path (an overlay module rebinding a port and adding a route to a
running app) is in ``tests/integration/test_bootstrap_overlay.py``.
"""

import asyncio
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Any, Protocol, cast

import pytest
from fastapi import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.adapters.account_country_adapter import NullAccountCountryAdapter
from gateway.adapters.agent_model_recommender_adapter import DecisionProviderRecommender
from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.adapters.billing_adapter import NullBillingAdapter
from gateway.adapters.entitlement_adapter import BaseEntitlementAdapter
from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.adapters.growth_signal_adapter import NullGrowthSignalAdapter
from gateway.adapters.identity_provider_adapter import DeploymentIdentityProviderAdapter
from gateway.adapters.model_provider_adapter import HostedProviderModelProviderAdapter
from gateway.adapters.provider_file_adapter import AnyLlmProviderFiles
from gateway.adapters.signup_invite_adapter import NullSignupInviteAdapter
from gateway.adapters.telemetry_storage_adapter import DatabaseTelemetryStorageAdapter
from gateway.container import (
    BootstrapError,
    Container,
    ContainerError,
    PortNotBoundError,
    PortShapeError,
    RouterContribution,
    build_container,
)
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.ports.account_country_port import AccountCountryPort
from gateway.ports.agent_model_recommender_port import AgentModelRecommenderPort
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.ports.billing_port import BillingPort
from gateway.ports.entitlement_port import EntitlementPort
from gateway.ports.file_storage_port import FileStoragePort
from gateway.ports.growth_signal_port import GrowthSignalPort
from gateway.ports.identity_provider_port import IdentityProviderPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.ports.signup_invite_port import SignupInvitePort
from gateway.ports.telemetry_storage_port import TelemetryStoragePort
from gateway.services.organizations import MembershipListener

# The core adapters ignore the session, so a placeholder stands in for one; a
# unit test of the wiring has no database and needs none.
NO_SESSION = cast(AsyncSession, None)
# Stands in for a request's session where an adapter needs one but the test never queries it.
A_SESSION = cast(AsyncSession, object())


class UnusedPort(Protocol):
    """A port nothing binds, for the not-bound path."""

    async def do_nothing(self) -> None: ...


class _ReboundBilling(NullBillingAdapter):
    """Stands in for an overlay's own billing adapter."""


# Every module name _write_bootstrap has handed out this test, so the autouse
# fixture below can take each back out of sys.modules afterwards.
_WRITTEN: set[str] = set()


@pytest.fixture(autouse=True)
def _forget_written_bootstraps() -> Generator[None]:
    """Leave ``sys.modules`` as the test found it.

    A written bootstrap is imported from ``tmp_path``, which is gone by the next
    test, so the module object must not outlive the test that wrote it.
    ``monkeypatch.delitem(..., raising=False)`` does not manage this on its own:
    on a name that is absent it records no undo entry (see ``MonkeyPatch``), so
    teardown restores whichever module the *first* such test left behind instead
    of clearing it, and that stale module is what survives the suite.
    """
    _WRITTEN.clear()
    yield
    for name in _WRITTEN:
        sys.modules.pop(name, None)
    _WRITTEN.clear()


def _write_bootstrap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, body: str) -> None:
    """Write an importable bootstrap module and put it on ``sys.path``."""
    (tmp_path / f"{name}.py").write_text(body)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    _WRITTEN.add(name)


def _no_membership_listener(uow: UnitOfWork) -> MembershipListener:
    return cast(MembershipListener, object())


def test_core_defaults_are_bound_for_every_port() -> None:
    container = build_container(membership_listener=_no_membership_listener)

    assert isinstance(container.resolve(BillingPort, NO_SESSION), NullBillingAdapter)
    assert isinstance(container.resolve(AccountCountryPort, NO_SESSION), NullAccountCountryAdapter)
    assert isinstance(container.resolve(EntitlementPort, NO_SESSION), BaseEntitlementAdapter)
    assert isinstance(container.resolve(ModelProviderPort, NO_SESSION), HostedProviderModelProviderAdapter)
    assert isinstance(container.resolve(GrowthSignalPort, NO_SESSION), NullGrowthSignalAdapter)
    assert isinstance(container.resolve(TelemetryStoragePort, NO_SESSION), DatabaseTelemetryStorageAdapter)
    assert isinstance(
        container.resolve(IdentityProviderPort, A_SESSION, uow=UnitOfWork(A_SESSION)),
        DeploymentIdentityProviderAdapter,
    )
    assert isinstance(container.resolve(ApiKeyFormatPort, NO_SESSION), DefaultApiKeyFormatAdapter)
    assert isinstance(container.resolve(ProviderFilePort, NO_SESSION), AnyLlmProviderFiles)


def test_no_selector_contributes_no_routers_and_says_so() -> None:
    container = build_container()

    assert container.router_contributions() == ()
    assert container.summary.startswith("no bootstrap, core defaults for ")
    for port in (
        AccountCountryPort,
        BillingPort,
        EntitlementPort,
        GrowthSignalPort,
        IdentityProviderPort,
        ModelProviderPort,
        TelemetryStoragePort,
    ):
        assert port.__name__ in container.summary


def test_file_storage_resolves_to_one_store_for_the_whole_container(tmp_path: Path) -> None:
    """The retention sweep reclaims the bytes the request path wrote, so both get one store."""
    container = build_container(config=GatewayConfig(files_backend="local", files_local_dir=str(tmp_path)))

    store = container.resolve(FileStoragePort, NO_SESSION)

    assert isinstance(store, LocalDirFileStore)
    assert container.resolve(FileStoragePort, NO_SESSION) is store


def test_file_storage_refuses_a_container_built_without_config() -> None:
    """With no config there is no ``files_backend`` to honor, so resolving says so."""
    container = build_container()

    with pytest.raises(ContainerError, match="FileStoragePort"):
        container.resolve(FileStoragePort, NO_SESSION)


def test_the_recommender_is_a_fresh_adapter_per_resolve() -> None:
    """The core answers from the deployment's own subagent router, with a fresh adapter per request.

    Fresh, because the adapter keeps the router it quoted for the call that
    follows, and one shared instance would let a request reprice another's.
    """
    container = build_container(config=GatewayConfig())

    recommender = container.resolve(AgentModelRecommenderPort, NO_SESSION)

    assert isinstance(recommender, DecisionProviderRecommender)
    assert container.resolve(AgentModelRecommenderPort, NO_SESSION) is not recommender


def test_the_model_provider_answers_nothing_without_a_unit_of_work() -> None:
    """The boot-time shape check passes no Unit of Work."""
    container = build_container(membership_listener=_no_membership_listener)

    adapter = container.resolve(ModelProviderPort, NO_SESSION)

    assert isinstance(adapter, HostedProviderModelProviderAdapter)
    assert asyncio.run(adapter.get_hosted_models(organization_id=None)) == {}


def test_the_model_provider_refuses_to_build_on_a_unit_of_work_without_a_service_builder() -> None:
    container = build_container(membership_listener=_no_membership_listener)

    with pytest.raises(ContainerError, match="hosted-provider service builder"):
        container.resolve(ModelProviderPort, A_SESSION, uow=UnitOfWork(A_SESSION))


def test_the_model_provider_builds_its_service_on_the_requests_unit_of_work() -> None:
    seen: list[UnitOfWork] = []

    def build(uow: UnitOfWork) -> Any:
        seen.append(uow)
        return object()

    container = build_container(membership_listener=_no_membership_listener, hosted_provider_service=build)
    uow = UnitOfWork(A_SESSION)

    adapter = container.resolve(ModelProviderPort, A_SESSION, uow=uow)

    assert isinstance(adapter, HostedProviderModelProviderAdapter)
    assert seen == [uow]


def test_the_identity_provider_refuses_to_build_without_a_session() -> None:
    container = build_container(config=GatewayConfig())

    with pytest.raises(ContainerError, match="a session and a unit of work are required"):
        container.resolve(IdentityProviderPort, NO_SESSION)


def test_the_identity_provider_refuses_to_build_without_a_unit_of_work() -> None:
    container = build_container(config=GatewayConfig())

    with pytest.raises(ContainerError, match="a session and a unit of work are required"):
        container.resolve(IdentityProviderPort, A_SESSION)


def test_the_identity_provider_refuses_to_build_without_a_membership_listener() -> None:
    container = build_container(config=GatewayConfig())

    with pytest.raises(ContainerError, match="a membership listener is required"):
        container.resolve(IdentityProviderPort, A_SESSION, uow=UnitOfWork(A_SESSION))


def test_the_identity_provider_builds_its_membership_listener_on_the_requests_unit_of_work() -> None:
    built_on: list[UnitOfWork] = []

    def build_listener(uow: UnitOfWork) -> MembershipListener:
        built_on.append(uow)
        return _no_membership_listener(uow)

    container = build_container(config=GatewayConfig(), membership_listener=build_listener)
    uow = UnitOfWork(A_SESSION)

    container.resolve(IdentityProviderPort, A_SESSION, uow=uow)

    assert built_on == [uow]


def test_a_plain_bind_replaces_a_unit_of_work_binding() -> None:
    """An overlay that rebinds the port with ``bind`` gets a session-only call, as every other port does."""
    container = build_container(config=GatewayConfig())
    adapter = object()
    container.bind(IdentityProviderPort, lambda session: adapter)

    assert container.resolve(IdentityProviderPort, A_SESSION, uow=UnitOfWork(A_SESSION)) is adapter


def test_resolve_refuses_a_port_nothing_bound() -> None:
    container = build_container()

    with pytest.raises(PortNotBoundError, match="UnusedPort"):
        container.resolve(UnusedPort, NO_SESSION)


def test_a_later_bind_replaces_an_earlier_one() -> None:
    container = build_container()
    replacement = _ReboundBilling

    container.bind(BillingPort, replacement)

    assert dict(container.bindings())[BillingPort] is replacement
    assert isinstance(container.resolve(BillingPort, NO_SESSION), _ReboundBilling)


def test_bindings_is_a_snapshot_not_a_live_view() -> None:
    container = build_container()
    before = dict(container.bindings())

    container.bind(BillingPort, _ReboundBilling)

    assert before[BillingPort] is not dict(container.bindings())[BillingPort]


def test_bootstrap_rebinds_a_port_and_contributes_a_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "probe_bootstrap",
        """
from fastapi import APIRouter

from gateway.container import Container, RouterContribution
from gateway.ports.entitlement_port import EntitlementPort

router = APIRouter()


class ProbeEntitlements:
    def __init__(self, session):
        self.session = session

    async def entitlements(self):
        return {"probe"}


def register(container: Container) -> None:
    container.bind(EntitlementPort, ProbeEntitlements)
    container.contribute_router(RouterContribution(capability="probe", router=router))
""",
    )

    container = build_container("probe_bootstrap:register")

    entitlements = container.resolve(EntitlementPort, NO_SESSION)
    assert type(entitlements).__name__ == "ProbeEntitlements"
    assert not isinstance(entitlements, BaseEntitlementAdapter)
    assert [contribution.capability for contribution in container.router_contributions()] == ["probe"]
    assert container.summary == ("probe_bootstrap:register rebound EntitlementPort, contributed routers for probe")


def test_a_bootstrap_binding_an_adapter_of_the_wrong_shape_fails_at_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An adapter written against an older port fails the boot, not the first request that reaches it."""
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "stale_bootstrap",
        """
from gateway.ports.model_provider_port import ModelProviderPort


class StaleModelProvider:
    def __init__(self, session):
        self.session = session

    async def resolve_hosted_credential(self, **kwargs):
        return None

    async def get_hosted_providers(self, **kwargs):
        return frozenset()


def register(container):
    container.bind(ModelProviderPort, StaleModelProvider)
""",
    )

    with pytest.raises(PortShapeError, match="StaleModelProvider, bound to ModelProviderPort, lacks get_hosted_models"):
        build_container("stale_bootstrap:register")


def test_a_growth_signal_adapter_written_before_record_action_fails_at_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the check, every create would commit and then fail as a 500 on the report."""
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "stale_growth_bootstrap",
        """
from gateway.ports.growth_signal_port import GrowthSignalPort


class StaleGrowthSignal:
    def __init__(self, session):
        del session

    async def record_signup(self, **kwargs):
        return None

    async def record_sign_in(self, **kwargs):
        return None

    async def record_activation(self, **kwargs):
        return None

    async def record_onboarding_completed(self, **kwargs):
        return None

    async def record_account_deleted(self, **kwargs):
        return None


def register(container):
    container.bind(GrowthSignalPort, StaleGrowthSignal)
""",
    )

    with pytest.raises(PortShapeError, match="StaleGrowthSignal, bound to GrowthSignalPort, lacks record_action"):
        build_container("stale_growth_bootstrap:register")


def test_a_signup_invite_adapter_written_before_allows_an_account_fails_at_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the check, a signup carrying an invitation fails as a 500 with no startup signal."""
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "stale_invite_bootstrap",
        """
from gateway.ports.signup_invite_port import SignupInvitePort


class StaleSignupInvite:
    def __init__(self, session):
        del session

    async def invited_email(self, token):
        return None


def register(container):
    container.bind(SignupInvitePort, StaleSignupInvite)
""",
    )

    with pytest.raises(PortShapeError, match="StaleSignupInvite, bound to SignupInvitePort, lacks allows_an_account"):
        build_container("stale_invite_bootstrap:register")


def test_a_signup_invite_adapter_that_inherits_the_port_stub_fails_at_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The port's own stub answers for no token, so an adapter carrying it entitles nothing."""
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "inherited_stub_bootstrap",
        """
from gateway.ports.signup_invite_port import SignupInvitePort


class InheritedStubInvite(SignupInvitePort):
    def __init__(self, session):
        del session

    async def invited_email(self, token):
        return None


def register(container):
    container.bind(SignupInvitePort, InheritedStubInvite)
""",
    )

    with pytest.raises(PortShapeError, match="InheritedStubInvite, bound to SignupInvitePort, lacks allows_an_account"):
        build_container("inherited_stub_bootstrap:register")


def test_a_signup_invite_adapter_that_delegates_allows_an_account_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An adapter may carry the method on the instance, which is an implementation like any other."""
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "delegating_invite_bootstrap",
        """
from gateway.adapters.signup_invite_adapter import NullSignupInviteAdapter
from gateway.ports.signup_invite_port import SignupInvitePort


class DelegatingInvite(SignupInvitePort):
    def __init__(self, session):
        del session
        self.allows_an_account = NullSignupInviteAdapter().allows_an_account


def register(container):
    container.bind(SignupInvitePort, DelegatingInvite)
""",
    )

    container = build_container("delegating_invite_bootstrap:register")

    assert "SignupInvitePort" in container.summary


def test_bootstrap_that_rebinds_nothing_leaves_the_core_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "inert_bootstrap",
        "def register(container):\n    return None\n",
    )

    container = build_container("inert_bootstrap:register")

    assert isinstance(container.resolve(BillingPort, NO_SESSION), NullBillingAdapter)
    assert container.summary == "inert_bootstrap:register rebound no ports"


def test_a_selector_with_surrounding_whitespace_still_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "spaced_bootstrap",
        "def register(container):\n    return None\n",
    )

    container = build_container("  spaced_bootstrap:register  ")

    assert "rebound no ports" in container.summary


@pytest.mark.parametrize(
    ("selector", "message"),
    [
        ("no_colon_here", "must be 'module:callable'"),
        (":register", "must be 'module:callable'"),
        ("module_only:", "must be 'module:callable'"),
        ("   ", "set but blank"),
    ],
)
def test_a_malformed_selector_refuses_to_boot(selector: str, message: str) -> None:
    with pytest.raises(BootstrapError, match=message):
        build_container(selector)


def test_a_missing_bootstrap_module_is_reported_as_not_found() -> None:
    with pytest.raises(BootstrapError, match="was not found"):
        build_container("gateway_bootstrap_that_does_not_exist:register")


def test_a_bootstrap_whose_own_import_fails_is_reported_as_such(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A module that exists but reaches for something that does not: distinct
    # from a wrong selector, and the message has to say which it was, or an
    # operator debugs the wrong half.
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "broken_bootstrap",
        "import a_dependency_that_is_not_installed\n\n\ndef register(container):\n    return None\n",
    )

    with pytest.raises(BootstrapError, match="failed to import"):
        build_container("broken_bootstrap:register")


def test_a_bootstrap_missing_its_callable_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_bootstrap(tmp_path, monkeypatch, "empty_bootstrap", "value = 1\n")

    with pytest.raises(BootstrapError, match="has no attribute 'register'"):
        build_container("empty_bootstrap:register")


def test_a_bootstrap_attribute_that_is_not_callable_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_bootstrap(tmp_path, monkeypatch, "value_bootstrap", "register = 1\n")

    with pytest.raises(BootstrapError, match="is not callable"):
        build_container("value_bootstrap:register")


def test_an_async_bootstrap_is_refused_rather_than_silently_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An ``async def register`` is callable, so without an explicit check it
    # passes every guard and the container calls it, gets a coroutine nobody
    # awaits, and boots the plain build with the selector's bindings silently
    # discarded. That is the failure this path exists to refuse, and every port
    # method being async makes it the easy mistake to make.
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "async_bootstrap",
        "from gateway.ports.billing_port import BillingPort\n\n\n"
        "async def register(container):\n    container.bind(BillingPort, _ReboundBilling)\n",
    )

    with pytest.raises(BootstrapError, match="is async"):
        build_container("async_bootstrap:register")


def test_an_async_callable_object_bootstrap_is_refused_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The hole the iscoroutinefunction guard alone leaves: an instance whose
    # __call__ is async is callable and is *not* a coroutine function, so it
    # passes every guard, gets called, and returns a coroutine whose body never
    # ran. Same silent drop, different route in, so it is refused at the result
    # instead of at the callable.
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "async_callable_bootstrap",
        "class Register:\n"
        "    async def __call__(self, container):\n"
        "        raise AssertionError('the body must never run')\n"
        "\n\n"
        "register = Register()\n",
    )

    with pytest.raises(BootstrapError, match="returned an awaitable"):
        build_container("async_callable_bootstrap:register")


def test_router_contributions_keep_their_order() -> None:
    container = Container()
    first = RouterContribution(capability="one", router=APIRouter())
    second = RouterContribution(capability="two", router=APIRouter())

    container.contribute_router(first)
    container.contribute_router(second)

    assert container.router_contributions() == (first, second)


def test_build_container_verifies_all_session_optional_ports_including_billing() -> None:
    container = build_container()
    assert container.resolve(BillingPort, NO_SESSION) is not None


def test_an_adapter_subclassing_a_protocol_without_implementing_a_stub_raises_port_shape_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "subclassed_stub_bootstrap",
        """
from gateway.ports.entitlement_port import EntitlementPort


class SubclassedEntitlements(EntitlementPort):
    def __init__(self, session):
        self.session = session


def register(container):
    container.bind(EntitlementPort, SubclassedEntitlements)
""",
    )

    with pytest.raises(PortShapeError, match="SubclassedEntitlements, bound to EntitlementPort, lacks entitlements"):
        build_container("subclassed_stub_bootstrap:register")


def test_an_adapter_subclassing_billing_port_inherits_default_sponsorship_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(
        tmp_path,
        monkeypatch,
        "billing_subclass_bootstrap",
        """
from gateway.ports.billing_port import BillingPort


class SubclassedBilling(BillingPort):
    def __init__(self, session):
        self.session = session

    async def balance(self, organization_id):
        return None

    async def charge(self, **kwargs):
        return None

    async def hold(self, **kwargs):
        return None

    async def settle(self, **kwargs):
        return None

    async def release(self, **kwargs):
        return None

    async def record_usage(self, **kwargs):
        return None

    async def apply_due_credit(self, **kwargs):
        return None

    async def concurrency_limit(self, **kwargs):
        return None

    async def release_hold(self, **kwargs):
        return None

    async def require_funds_on_deposit(self, **kwargs):
        return None


def register(container):
    container.bind(BillingPort, SubclassedBilling)
""",
    )

    container = build_container("billing_subclass_bootstrap:register")
    assert type(container.resolve(BillingPort, NO_SESSION)).__name__ == "SubclassedBilling"


def test_the_signup_invite_port_knows_no_token_without_a_unit_of_work() -> None:
    """The boot-time shape check passes no Unit of Work."""
    container = build_container(membership_listener=_no_membership_listener)

    adapter = container.resolve(SignupInvitePort, NO_SESSION)

    assert isinstance(adapter, NullSignupInviteAdapter)
    assert asyncio.run(adapter.allows_an_account("a-token", claimed_address="ada@example.com")) is False


def test_the_signup_invite_port_refuses_to_build_on_a_unit_of_work_without_a_reader_builder() -> None:
    container = build_container(membership_listener=_no_membership_listener)

    with pytest.raises(ContainerError, match="signup-invite builder"):
        container.resolve(SignupInvitePort, A_SESSION, uow=UnitOfWork(A_SESSION))


def test_the_signup_invite_port_reads_through_the_requests_unit_of_work() -> None:
    """The reader locks rows the signup keeps, so it must hold the caller's own block."""
    seen: list[UnitOfWork] = []

    def build(uow: UnitOfWork) -> Any:
        seen.append(uow)
        return NullSignupInviteAdapter()

    container = build_container(membership_listener=_no_membership_listener, signup_invite=build)
    uow = UnitOfWork(A_SESSION)

    container.resolve(SignupInvitePort, A_SESSION, uow=uow)

    assert seen == [uow]
