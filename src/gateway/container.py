"""A plain mapping, deliberately not a DI framework; only real ports belong."""

import ast
import functools
import importlib
import inspect
import textwrap
from collections.abc import Callable, ItemsView
from dataclasses import dataclass
from typing import Any, TypeVar, cast, get_protocol_members

from fastapi import APIRouter
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.adapters.account_country_adapter import NullAccountCountryAdapter
from gateway.adapters.agent_model_recommender_adapter import DecisionProviderRecommender
from gateway.adapters.api_key_format_adapter import DefaultApiKeyFormatAdapter
from gateway.adapters.billing_adapter import NullBillingAdapter
from gateway.adapters.code_execution_adapter import build_code_execution_port, verify_code_execution_ready
from gateway.adapters.content_key_adapter import build_content_key_port
from gateway.adapters.entitlement_adapter import BaseEntitlementAdapter
from gateway.adapters.feedback_delivery_adapter import ReceiverFeedbackDeliveryAdapter
from gateway.adapters.file_storage_adapter import build_file_storage_port
from gateway.adapters.growth_signal_adapter import NullGrowthSignalAdapter
from gateway.adapters.identity_provider_adapter import DeploymentIdentityProviderAdapter
from gateway.adapters.memory_backend_adapter import (
    BuiltinMemoryBackendResolver,
    OtariMemoryBackend,
    ProviderMemoryBackendResolver,
)
from gateway.adapters.memory_provider_types_adapter import external_memory_provider_types
from gateway.adapters.memory_ranking_adapter import HttpMemoryRanking
from gateway.adapters.model_provider_adapter import HostedProviderModelProviderAdapter
from gateway.adapters.provider_file_adapter import AnyLlmProviderFiles
from gateway.adapters.rate_limit_store_adapter import build_rate_limit_store
from gateway.adapters.signup_address_adapter import NullSignupAddressAdapter
from gateway.adapters.signup_challenge_adapter import NullSignupChallengeAdapter
from gateway.adapters.signup_invite_adapter import NullSignupInviteAdapter
from gateway.adapters.telemetry_storage_adapter import DatabaseTelemetryStorageAdapter
from gateway.adapters.usage_signal_adapter import NullUsageSignalAdapter
from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger
from gateway.ports.account_country_port import AccountCountryPort
from gateway.ports.agent_model_recommender_port import AgentModelRecommenderPort
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.ports.billing_port import BillingPort
from gateway.ports.code_execution_port import CodeExecutionPort
from gateway.ports.content_key_port import ContentKeyPort
from gateway.ports.entitlement_port import EntitlementPort
from gateway.ports.feedback_delivery_port import FeedbackDeliveryPort
from gateway.ports.file_storage_port import FileStoragePort
from gateway.ports.growth_signal_port import GrowthSignalPort
from gateway.ports.identity_provider_port import IdentityProviderPort
from gateway.ports.memory_backend_port import MemoryBackend
from gateway.ports.memory_backend_resolver_port import (
    MemoryBackendChooser,
    MemoryBackendResolver,
)
from gateway.ports.memory_ranking_port import MemoryRankingPort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.ports.rate_limit_store_port import RateLimitStorePort
from gateway.ports.signup_address_port import SignupAddressPort
from gateway.ports.signup_challenge_port import SignupChallengePort
from gateway.ports.signup_invite_port import SignupInvitePort
from gateway.ports.telemetry_storage_port import TelemetryStoragePort
from gateway.ports.usage_signal_port import UsageSignalPort
from gateway.repositories.tenancy import UserRepository
from gateway.services.memory import (
    MemoryBackendFactory,
    MemoryProviderService,
    MemoryProviderTypes,
    MemoryService,
    ProviderCallMeter,
)
from gateway.services.organizations import MembershipListener
from gateway.services.providers import HostedProviderService
from gateway.services.tenancy import forget_unproven_access
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.tools import sandbox_api_key

T = TypeVar("T")

# ``Callable[..., T]`` rather than ``type[T]`` because mypy refuses an abstract Protocol class where
# ``type[T]`` is expected; a key is never instantiated.
PortKey = Callable[..., T]
# The session may be ``None`` (the boot-time shape check resolves with none), so an adapter that
# needs one must say what it does without.
PortFactory = Callable[[AsyncSession | None], T]
# The membership listener writes through the open Unit of Work block, and only ``get_unit_of_work``
# may construct one.
UnitOfWorkPortFactory = Callable[[AsyncSession | None, UnitOfWork | None], T]
MembershipListenerBuilder = Callable[[UnitOfWork], MembershipListener]
HostedProviderServiceBuilder = Callable[[UnitOfWork], HostedProviderService]
MemoryServiceBuilder = Callable[[UnitOfWork], MemoryService]
MemoryProviderServiceBuilder = Callable[[UnitOfWork], MemoryProviderService]
MemoryProviderTypesSource = Callable[[], MemoryProviderTypes]
MemoryProviderMeterSource = Callable[[], ProviderCallMeter | None]
SignupInvitePortBuilder = Callable[[UnitOfWork], SignupInvitePort]
Register = Callable[["Container"], None]


@dataclass(frozen=True)
class RouterContribution:
    """Entitlement is not authentication: a contributed route is open unless it declares its own
    credential.
    """

    capability: str
    router: APIRouter


class ContainerError(Exception): ...


class PortNotBoundError(ContainerError):
    def __init__(self, port: PortKey[Any]) -> None:
        name = getattr(port, "__name__", repr(port))
        super().__init__(f"No adapter is bound for port {name}")
        self.port = port


class BootstrapError(ContainerError): ...


class PortShapeError(ContainerError): ...


class Container:
    """Attached to ``app.state`` rather than module-global, so two apps in one process (as the test
    suite builds) never share one.
    """

    def __init__(self) -> None:
        self._factories: dict[Any, PortFactory[Any] | UnitOfWorkPortFactory[Any]] = {}
        self._unit_of_work_ports: set[Any] = set()
        self._router_contributions: list[RouterContribution] = []
        self.summary = "unbuilt"

    def bind(self, port: PortKey[T], factory: PortFactory[T]) -> None:
        """A later bind for the same port replaces an earlier one."""
        self._factories[port] = factory
        self._unit_of_work_ports.discard(port)

    def bind_with_unit_of_work(self, port: PortKey[T], factory: UnitOfWorkPortFactory[T]) -> None:
        self._factories[port] = factory
        self._unit_of_work_ports.add(port)

    def bindings(self) -> ItemsView[Any, PortFactory[Any] | UnitOfWorkPortFactory[Any]]:
        """A snapshot so iterating stays safe while a bootstrap binds; for the composition root to
        report rebinds, not resolution.
        """
        return dict(self._factories).items()

    def resolve(self, port: PortKey[T], session: AsyncSession | None, *, uow: UnitOfWork | None = None) -> T:
        """``uow`` reaches only a factory bound with :meth:`bind_with_unit_of_work`."""
        factory = self._factories.get(port)
        if factory is None:
            raise PortNotBoundError(port)
        if port in self._unit_of_work_ports:
            return cast(UnitOfWorkPortFactory[T], factory)(session, uow)
        return cast(PortFactory[T], factory)(session)

    def contribute_router(self, contribution: RouterContribution) -> None:
        self._router_contributions.append(contribution)

    def router_contributions(self) -> tuple[RouterContribution, ...]:
        return tuple(self._router_contributions)


def _verify_port_shape(container: Container, port: type[Any]) -> None:
    """A bind checks nothing, so an overlay written against an older port shape 500s on the first
    call to a missing method.
    """
    adapter = container.resolve(port, None)
    missing = sorted(name for name in get_protocol_members(port) if not _carries_its_own(adapter, port, name))
    if missing:
        msg = f"{type(adapter).__name__}, bound to {_port_name(port)}, lacks {', '.join(missing)}"
        raise PortShapeError(msg)


def _is_protocol_stub(fn: object) -> bool:
    try:
        source = inspect.getsource(fn)  # type: ignore[arg-type]
    except (OSError, TypeError):
        return False
    tree = ast.parse(textwrap.dedent(source))
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    body = tree.body[0].body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    if len(body) != 1:
        return False
    only = body[0]
    return isinstance(only, ast.Pass) or (
        isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis
    )


def _carries_its_own(adapter: object, port: type[Any], name: str) -> bool:
    """An adapter subclassing an older shape of the port inherits its stub; concrete default methods
    defined on the protocol are accepted, ``...`` and ``pass`` stubs are not.
    """
    if not hasattr(adapter, name):
        return False
    declared = inspect.getattr_static(port, name, None)
    if declared is None:
        return True
    if inspect.getattr_static(adapter, name, None) is declared:
        return not _is_protocol_stub(declared)
    return True


def _api_key_format_adapter(session: AsyncSession | None) -> ApiKeyFormatPort:
    return DefaultApiKeyFormatAdapter(session)


def _account_country_adapter(session: AsyncSession | None) -> AccountCountryPort:
    return NullAccountCountryAdapter(session)


def _billing_adapter(session: AsyncSession | None) -> BillingPort:
    return NullBillingAdapter(session)


def _entitlement_adapter(session: AsyncSession | None) -> EntitlementPort:
    return BaseEntitlementAdapter(session)


def _model_provider_adapter_factory(
    hosted_provider_service: HostedProviderServiceBuilder | None,
) -> UnitOfWorkPortFactory[ModelProviderPort]:
    """The adapter reads the hosted-providers store, so it needs the request's Unit of Work; without
    one (boot-time shape check) it answers nothing.
    """

    def build(session: AsyncSession | None, uow: UnitOfWork | None) -> ModelProviderPort:
        del session
        if uow is None:
            return HostedProviderModelProviderAdapter(None)
        if hosted_provider_service is None:
            msg = f"a hosted-provider service builder is required to build {_port_name(ModelProviderPort)}"
            raise ContainerError(msg)
        return HostedProviderModelProviderAdapter(hosted_provider_service(uow))

    return build


def _telemetry_storage_adapter(session: AsyncSession | None) -> TelemetryStoragePort:
    return DatabaseTelemetryStorageAdapter(session)


def _feedback_delivery_adapter(session: AsyncSession | None) -> FeedbackDeliveryPort:
    return ReceiverFeedbackDeliveryAdapter()


def _growth_signal_adapter(session: AsyncSession | None) -> GrowthSignalPort:
    return NullGrowthSignalAdapter(session)


def _signup_address_adapter(session: AsyncSession | None) -> SignupAddressPort:
    del session
    return NullSignupAddressAdapter()


def _signup_challenge_adapter(session: AsyncSession | None) -> SignupChallengePort:
    del session
    return NullSignupChallengeAdapter()


def _signup_invite_adapter_factory(
    signup_invite: SignupInvitePortBuilder | None,
) -> UnitOfWorkPortFactory[SignupInvitePort]:
    """Without a Unit of Work (boot-time shape check) no token is presented, so the Null Object
    stands in.
    """

    def build(session: AsyncSession | None, uow: UnitOfWork | None) -> SignupInvitePort:
        del session
        if uow is None:
            return NullSignupInviteAdapter()
        if signup_invite is None:
            msg = f"a signup-invite builder is required to build {_port_name(SignupInvitePort)}"
            raise ContainerError(msg)
        return signup_invite(uow)

    return build


def _usage_signal_adapter(session: AsyncSession | None) -> UsageSignalPort:
    return NullUsageSignalAdapter()


def _identity_provider_adapter_factory(
    config: GatewayConfig | None,
    membership_listener: MembershipListenerBuilder | None,
) -> UnitOfWorkPortFactory[IdentityProviderPort]:
    """An open signup creates a workspace membership, so the adapter needs the request's Unit of
    Work.
    """

    def build(session: AsyncSession | None, uow: UnitOfWork | None) -> IdentityProviderPort:
        if session is None or uow is None:
            msg = f"a session and a unit of work are required to build {_port_name(IdentityProviderPort)}"
            raise ContainerError(msg)
        if membership_listener is None:
            msg = f"a membership listener is required to build {_port_name(IdentityProviderPort)}"
            raise ContainerError(msg)
        return DeploymentIdentityProviderAdapter(
            UserRepository(session),
            OrganizationService(
                session,
                membership_listener=membership_listener(uow),
                uow=uow,
            ),
            functools.partial(forget_unproven_access, session),
            open_signup=bool(config and config.open_signup),
        )

    return build


def _provider_file_adapter(session: AsyncSession | None) -> ProviderFilePort:
    return AnyLlmProviderFiles()


def _load_register(selector: str) -> Register:
    """A bootstrap module that exists but fails to import is reported as its own failure, distinct
    from a selector naming a module that is not there.
    """
    module_path, separator, attribute = selector.strip().partition(":")
    if not separator or not module_path or not attribute:
        msg = f"OTARI_BOOTSTRAP must be 'module:callable', got {selector!r}"
        raise BootstrapError(msg)

    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as error:
        # The named module (or a package on its path) being absent is a wrong
        # selector; anything else missing is a broken bootstrap.
        missing = error.name or ""
        if module_path == missing or module_path.startswith(missing + "."):
            msg = f"Bootstrap module {module_path!r} was not found"
        else:
            msg = f"Bootstrap module {module_path!r} failed to import"
        raise BootstrapError(msg) from error
    except ImportError as error:
        msg = f"Bootstrap module {module_path!r} failed to import"
        raise BootstrapError(msg) from error

    register = getattr(module, attribute, None)
    if register is None:
        msg = f"Bootstrap module {module_path!r} has no attribute {attribute!r}"
        raise BootstrapError(msg)
    if not callable(register):
        msg = f"Bootstrap {selector!r} is not callable"
        raise BootstrapError(msg)
    if inspect.iscoroutinefunction(register):
        # An ``async def register`` passes the callable check, but calling it only builds a
        # coroutine nobody awaits and silently drops every bind, so it is refused by name.
        msg = f"Bootstrap {selector!r} is async; the container is built synchronously, so register must be a plain def"
        raise BootstrapError(msg)

    return cast(Register, register)


def _code_execution_adapter_factory(config: GatewayConfig | None) -> PortFactory[CodeExecutionPort]:
    """Takes config because ``sandbox_provider`` is a deployment setting; a container built without
    config raises on resolve.
    """

    def factory(session: AsyncSession | None) -> CodeExecutionPort:
        del session
        if config is None:
            msg = "CodeExecutionPort needs the deployment config; build the container with it"
            raise ContainerError(msg)
        provider = config.effective_sandbox_provider()
        return build_code_execution_port(config, hosted_api_key=lambda: sandbox_api_key(provider))

    return factory


def _file_storage_port_factory(config: GatewayConfig | None) -> PortFactory[FileStoragePort]:
    """The store is built on first resolve and reused so the retention sweep and request path share
    it.
    """
    store: FileStoragePort | None = None

    def factory(session: AsyncSession | None) -> FileStoragePort:
        del session
        nonlocal store
        if config is None:
            msg = "FileStoragePort needs the deployment config; build the container with it"
            raise ContainerError(msg)
        if store is None:
            store = build_file_storage_port(config)
        return store

    return factory


def _content_key_port_factory(config: GatewayConfig | None) -> PortFactory[ContentKeyPort]:
    """Built on first resolve and reused, so a process holds one KMS client."""
    keys: ContentKeyPort | None = None

    def factory(session: AsyncSession | None) -> ContentKeyPort:
        del session
        nonlocal keys
        if config is None:
            msg = "ContentKeyPort needs the deployment config; build the container with it"
            raise ContainerError(msg)
        if keys is None:
            keys = build_content_key_port(config)
        return keys

    return factory


def _memory_ranking_port_factory(url: str, token: str) -> PortFactory[MemoryRankingPort]:
    """The ``MemoryRankingPort`` factory for a memory service at ``url``.

    Built on first resolve and reused, so a process holds one connection pool to the service.
    """
    ranking: MemoryRankingPort | None = None

    def factory(session: AsyncSession | None) -> MemoryRankingPort:
        del session
        nonlocal ranking
        if ranking is None:
            ranking = HttpMemoryRanking(url, token)
        return ranking

    return factory


def memory_provider_types() -> MemoryProviderTypes:
    """The memory provider types this build connects, for an app to hold."""
    return external_memory_provider_types()


def _memory_backend_resolver_factory(
    memory_service: MemoryServiceBuilder | None,
    memory_providers: MemoryProviderServiceBuilder | None,
    memory_provider_types: MemoryProviderTypesSource | None,
    memory_provider_meter: MemoryProviderMeterSource | None = None,
) -> UnitOfWorkPortFactory[MemoryBackendChooser]:
    """The core ``MemoryBackendResolver`` factory: the provider each workspace's levels chose.

    Otari's own memory runs on the memory service of the call's Unit of Work, which ``memory_service`` builds,
    and the choice is read by the provider service ``memory_providers`` builds on it; both builders live in the
    API layer, as the hosted-provider service's does. ``memory_provider_types`` is read on each call, so the
    registry the app holds is the one in force. A container built without the provider service, as a worker's
    is, answers Otari's own memory for every workspace. ``memory_provider_meter`` is read on each call too, and
    meters every call to a stored provider where it gives one.
    """

    def build(session: AsyncSession | None, uow: UnitOfWork | None) -> MemoryBackendChooser:
        del session
        if uow is None or memory_service is None:
            port = _port_name(MemoryBackendResolver)
            msg = f"a unit of work and a memory service builder are required to build {port}"
            raise ContainerError(msg)

        def builtin() -> MemoryBackend:
            return OtariMemoryBackend(memory_service(uow))

        if memory_providers is None or memory_provider_types is None:
            return BuiltinMemoryBackendResolver(builtin())
        meter = memory_provider_meter() if memory_provider_meter is not None else None
        return ProviderMemoryBackendResolver(
            memory_providers(uow), MemoryBackendFactory(memory_provider_types(), meter), builtin
        )

    return build


def _rate_limit_store_port_factory(config: GatewayConfig | None) -> PortFactory[RateLimitStorePort]:
    """Built on first resolve and reused, so every request counts in one store and a process holds
    one connection pool.
    """
    store: RateLimitStorePort | None = None

    def factory(session: AsyncSession | None) -> RateLimitStorePort:
        del session
        nonlocal store
        if config is None:
            msg = "RateLimitStorePort needs the deployment config; build the container with it"
            raise ContainerError(msg)
        if store is None:
            store = build_rate_limit_store(config)
        return store

    return factory


def _agent_model_recommender(session: AsyncSession | None) -> AgentModelRecommenderPort:
    """Fresh per resolve because the adapter keeps the router it quoted for the next call."""
    del session
    return DecisionProviderRecommender()


def build_container(
    bootstrap_selector: str | None = None,
    config: GatewayConfig | None = None,
    *,
    membership_listener: MembershipListenerBuilder | None = None,
    hosted_provider_service: HostedProviderServiceBuilder | None = None,
    memory_service: MemoryServiceBuilder | None = None,
    memory_providers: MemoryProviderServiceBuilder | None = None,
    memory_provider_types: MemoryProviderTypesSource | None = None,
    memory_provider_meter: MemoryProviderMeterSource | None = None,
    signup_invite: SignupInvitePortBuilder | None = None,
) -> Container:
    """``membership_listener``, ``hosted_provider_service``, ``signup_invite`` and the memory builders
    are parameters because their builders live in the API layer, which this module cannot import.
    ``memory_service`` builds the service Otari's own memory backend runs on, ``memory_providers`` the
    one that reads which provider each workspace chose over the types ``memory_provider_types`` gives,
    and ``memory_provider_meter`` gives where calls to those providers are metered.
    """
    container = Container()
    # A bootstrap may rebind any of these; billing has no core implementation, so the default is a
    # Null Object.
    container.bind(BillingPort, _billing_adapter)
    container.bind(AccountCountryPort, _account_country_adapter)
    container.bind(EntitlementPort, _entitlement_adapter)
    container.bind_with_unit_of_work(ModelProviderPort, _model_provider_adapter_factory(hosted_provider_service))
    container.bind(GrowthSignalPort, _growth_signal_adapter)
    container.bind(SignupAddressPort, _signup_address_adapter)
    container.bind(SignupChallengePort, _signup_challenge_adapter)
    container.bind_with_unit_of_work(SignupInvitePort, _signup_invite_adapter_factory(signup_invite))
    # Resolved once, when the usage log writer is built.
    container.bind(UsageSignalPort, _usage_signal_adapter)
    container.bind(TelemetryStoragePort, _telemetry_storage_adapter)
    container.bind_with_unit_of_work(
        IdentityProviderPort, _identity_provider_adapter_factory(config, membership_listener)
    )
    container.bind(ApiKeyFormatPort, _api_key_format_adapter)
    container.bind(CodeExecutionPort, _code_execution_adapter_factory(config))
    container.bind(FileStoragePort, _file_storage_port_factory(config))
    container.bind(ContentKeyPort, _content_key_port_factory(config))
    # An overlay that must not hand a managed credential to this process binds a transfer of its
    # own.
    container.bind(ProviderFilePort, _provider_file_adapter)
    container.bind(RateLimitStorePort, _rate_limit_store_port_factory(config))
    container.bind(AgentModelRecommenderPort, _agent_model_recommender)
    container.bind(FeedbackDeliveryPort, _feedback_delivery_adapter)
    # Memory's recall ranking: bound only where the deployment runs a memory
    # service apart. Unbound, the memory service ranks in this process.
    if config is not None and config.memory_service_url and config.memory_service_token:
        container.bind(
            MemoryRankingPort, _memory_ranking_port_factory(config.memory_service_url, config.memory_service_token)
        )
    # Where a workspace's agent memory is kept: the base answers Otari's own
    # memory for every workspace. A deployment that connects other memory
    # services binds a resolver that answers by the workspace's choice.
    resolver = _memory_backend_resolver_factory(
        memory_service, memory_providers, memory_provider_types, memory_provider_meter
    )
    container.bind_with_unit_of_work(MemoryBackendResolver, resolver)
    container.bind_with_unit_of_work(MemoryBackendChooser, resolver)
    if config is not None:
        # Asked once at build: selecting a hosted provider publishes code execution on
        # ``/v1/tools``, so a missing credential would surface as a 502.
        verify_code_execution_ready(config)

    if bootstrap_selector is None:
        container.summary = f"no bootstrap, core defaults for {_port_names(container)}"
        logger.debug("Composition root: %s", container.summary)
        return container
    if not bootstrap_selector.strip():
        # A blank-but-present selector is a broken deployment, so boot is refused.
        msg = "OTARI_BOOTSTRAP is set but blank; unset it to run without a bootstrap"
        raise BootstrapError(msg)

    defaults = dict(container.bindings())
    outcome = _load_register(bootstrap_selector)(container)
    if inspect.isawaitable(outcome):
        # A callable object with ``async def __call__`` is not a coroutine function and never runs;
        # closing the coroutine avoids a warning.
        outcome.close()
        msg = (
            f"Bootstrap {bootstrap_selector!r} returned an awaitable; the container is built "
            "synchronously, so register must run to completion when called"
        )
        raise BootstrapError(msg)
    rebound = sorted(_port_name(port) for port, factory in container.bindings() if defaults.get(port) is not factory)
    _verify_port_shape(container, ApiKeyFormatPort)
    _verify_port_shape(container, AccountCountryPort)
    _verify_port_shape(container, BillingPort)
    _verify_port_shape(container, EntitlementPort)
    _verify_port_shape(container, TelemetryStoragePort)
    _verify_port_shape(container, ProviderFilePort)
    _verify_port_shape(container, ModelProviderPort)
    _verify_port_shape(container, UsageSignalPort)
    _verify_port_shape(container, FeedbackDeliveryPort)
    _verify_port_shape(container, GrowthSignalPort)
    _verify_port_shape(container, SignupAddressPort)
    _verify_port_shape(container, SignupChallengePort)
    _verify_port_shape(container, SignupInvitePort)
    container.summary = f"{bootstrap_selector} rebound {', '.join(rebound) or 'no ports'}"
    contributed = ", ".join(contribution.capability for contribution in container.router_contributions())
    if contributed:
        container.summary += f", contributed routers for {contributed}"
    logger.info("Composition root: %s", container.summary)
    return container


def _port_name(port: PortKey[Any]) -> str:
    name: str = getattr(port, "__name__", repr(port))
    return name


def _port_names(container: Container) -> str:
    return ", ".join(sorted(_port_name(port) for port, _ in container.bindings()))
