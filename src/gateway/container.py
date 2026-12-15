"""Composition root: the one place that names a concrete adapter.

The container is a process-level registry of ``Port -> factory`` bindings,
built once per app in ``create_app`` and read per request through
``gateway.api.deps``. It is a plain mapping, deliberately not a
dependency-injection framework and not entry-point auto-discovery: only a
handful of ports ever need swapping, and only at startup, so the whole wiring
is readable in this one file and there is no install-time magic to trace
(``ARCHITECTURE.md``, "How a port is resolved").

Every port is bound here to a working core adapter, real or Null Object, so
Otari runs with no overlay present and behaves as it does today. Only real
ports belong here. A plain, single-implementation service stays wired directly
as an ordinary FastAPI dependency; routing one through the container would
claim a swap point that does not exist.

An overlay rebinds ports without editing any Otari source file, by pointing
``OTARI_BOOTSTRAP`` at a ``module:callable`` selector. The callable receives
this container after the core defaults are bound, and may rebind any port and
contribute routers of its own. Unset, the defaults stand.
"""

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
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.ports.rate_limit_store_port import RateLimitStorePort
from gateway.ports.signup_address_port import SignupAddressPort
from gateway.ports.signup_challenge_port import SignupChallengePort
from gateway.ports.signup_invite_port import SignupInvitePort
from gateway.ports.telemetry_storage_port import TelemetryStoragePort
from gateway.ports.usage_signal_port import UsageSignalPort
from gateway.repositories.tenancy import UserRepository
from gateway.services.organizations import MembershipListener
from gateway.services.providers import HostedProviderService
from gateway.services.tenancy import forget_unproven_access
from gateway.services.tenancy.organization_service import OrganizationService
from gateway.services.tools import sandbox_api_key

T = TypeVar("T")

# The registry key: the port's ``Protocol`` class object itself, so a caller
# names the port and nothing else. Spelled ``Callable[..., T]`` rather than the
# more obvious ``type[T]`` because a Protocol class is abstract, and mypy
# refuses one where ``type[T]`` is expected on the assumption that the argument
# is about to be instantiated. A key is never instantiated; the callable form
# keys on the same class object and still carries ``T`` through to
# :meth:`Container.resolve`.
PortKey = Callable[..., T]
# A port is resolved per request against that request's database session; an
# adapter that needs no session ignores it. The session may be ``None`` (the
# boot-time shape check resolves with none), so an adapter that needs one must
# say what it does without.
PortFactory = Callable[[AsyncSession | None], T]
# A port whose adapter writes workspace membership also needs the request's Unit
# of Work, because the membership listener writes through its open block and only
# ``get_unit_of_work`` may construct one.
UnitOfWorkPortFactory = Callable[[AsyncSession | None, UnitOfWork | None], T]
MembershipListenerBuilder = Callable[[UnitOfWork], MembershipListener]
HostedProviderServiceBuilder = Callable[[UnitOfWork], HostedProviderService]
SignupInvitePortBuilder = Callable[[UnitOfWork], SignupInvitePort]
Register = Callable[["Container"], None]


@dataclass(frozen=True)
class RouterContribution:
    """One router an overlay mounts on top of Otari's own.

    The additive half of the seam: nothing is swapped here, a surface is added
    and made conditional. Every route the router exposes is served only when
    the deployment is entitled to ``capability``, resolved through
    ``EntitlementPort``, because hiding a link in a dashboard is not
    authorization and a route mounted into this process has to refuse for
    itself.

    **Entitlement is not authentication, and the mount point adds none.**
    ``capability`` answers "is this build licensed for this surface", a
    deployment-wide question that names no caller, so on an entitled deployment
    a contributed route is reachable by anyone unless the router says otherwise.
    Declare the credential each route needs on the route, the way Otari's own
    routers do (``verify_master_key`` or ``verify_api_key_or_master_key`` per
    route in ``gateway.api.routes``); Otari mounts no router-level default here
    because there is no single right answer to mount. The choice differs per
    route, a contributed route may be deliberately public, and
    ``verify_api_key_or_master_key`` resolves ``get_db``.
    """

    capability: str
    router: APIRouter


class ContainerError(Exception):
    """Base error for composition-root wiring failures."""


class PortNotBoundError(ContainerError):
    """Raised when a port is resolved but no adapter has been bound to it."""

    def __init__(self, port: PortKey[Any]) -> None:
        name = getattr(port, "__name__", repr(port))
        super().__init__(f"No adapter is bound for port {name}")
        self.port = port


class BootstrapError(ContainerError):
    """Raised when the bootstrap module ``OTARI_BOOTSTRAP`` names cannot be loaded."""


class PortShapeError(ContainerError):
    """Raised when a bootstrap binds an adapter that lacks a method its port declares."""


class Container:
    """A registry mapping each port to the adapter that satisfies it.

    Built once per app with the core bindings plus whatever the configured
    bootstrap rebinds, then read per request. Attached to ``app.state`` rather
    than kept module-global, so two apps in one process (as the test suite
    builds) never share one.
    """

    def __init__(self) -> None:
        self._factories: dict[Any, PortFactory[Any] | UnitOfWorkPortFactory[Any]] = {}
        self._unit_of_work_ports: set[Any] = set()
        self._router_contributions: list[RouterContribution] = []
        # One line naming what this container was built from, logged by
        # build_container and asserted on by tests.
        self.summary = "unbuilt"

    def bind(self, port: PortKey[T], factory: PortFactory[T]) -> None:
        """Bind ``port`` to ``factory``, so a bootstrap can replace a core default.

        A later bind for the same port replaces an earlier one.
        """
        self._factories[port] = factory
        self._unit_of_work_ports.discard(port)

    def bind_with_unit_of_work(self, port: PortKey[T], factory: UnitOfWorkPortFactory[T]) -> None:
        """Bind ``port`` to a factory that also receives the request's Unit of Work."""
        self._factories[port] = factory
        self._unit_of_work_ports.add(port)

    def bindings(self) -> ItemsView[Any, PortFactory[Any] | UnitOfWorkPortFactory[Any]]:
        """Return a snapshot of the (port, factory) pairs bound so far.

        A snapshot rather than a live view, so iterating it stays safe while a
        bootstrap binds. For the composition root itself, which compares a
        bootstrap's bindings against the defaults to report what it rebound.
        Not a resolution path; callers use :meth:`resolve`.
        """
        return dict(self._factories).items()

    def resolve(self, port: PortKey[T], session: AsyncSession | None, *, uow: UnitOfWork | None = None) -> T:
        """Return the adapter bound to ``port``, built for this request's session.

        ``uow`` reaches only a factory bound with :meth:`bind_with_unit_of_work`.

        Raises:
            PortNotBoundError: If no adapter has been bound to ``port``.

        """
        factory = self._factories.get(port)
        if factory is None:
            raise PortNotBoundError(port)
        if port in self._unit_of_work_ports:
            return cast(UnitOfWorkPortFactory[T], factory)(session, uow)
        return cast(PortFactory[T], factory)(session)

    def contribute_router(self, contribution: RouterContribution) -> None:
        """Record a router this build mounts on top of Otari's own."""
        self._router_contributions.append(contribution)

    def router_contributions(self) -> tuple[RouterContribution, ...]:
        """Return the recorded router contributions, in contribution order."""
        return tuple(self._router_contributions)


def _verify_port_shape(container: Container, port: type[Any]) -> None:
    """Refuse to boot on an adapter that lacks a method ``port`` declares.

    A port is a plain ``Protocol`` and a bind checks nothing, so an overlay
    written against an older shape of the port binds cleanly and fails on the
    first request that reaches the missing method, as a 500 with no startup
    signal. Checked for the ports whose adapters build with no session.

    Raises:
        PortShapeError: the bound adapter lacks one of the port's methods.

    """
    adapter = container.resolve(port, None)
    missing = sorted(name for name in get_protocol_members(port) if not _carries_its_own(adapter, port, name))
    if missing:
        msg = f"{type(adapter).__name__}, bound to {_port_name(port)}, lacks {', '.join(missing)}"
        raise PortShapeError(msg)


def _is_protocol_stub(fn: object) -> bool:
    """Whether ``fn`` has only an empty ``...`` or ``pass`` body."""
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
    """Whether ``adapter`` brings its own ``name``, rather than the stub ``port`` declares.

    An adapter written against an older shape of the port, and subclassing it, inherits that stub.
    Concrete default methods defined on the protocol itself are accepted; ``...`` / ``pass`` stubs are not.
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
    """Build the core ``ApiKeyFormatPort`` adapter for one request."""
    return DefaultApiKeyFormatAdapter(session)


def _account_country_adapter(session: AsyncSession | None) -> AccountCountryPort:
    """Build the core ``AccountCountryPort`` adapter for one request."""
    return NullAccountCountryAdapter(session)


def _billing_adapter(session: AsyncSession | None) -> BillingPort:
    """Build the core ``BillingPort`` adapter for one request."""
    return NullBillingAdapter(session)


def _entitlement_adapter(session: AsyncSession | None) -> EntitlementPort:
    """Build the core ``EntitlementPort`` adapter for one request."""
    return BaseEntitlementAdapter(session)


def _model_provider_adapter_factory(
    hosted_provider_service: HostedProviderServiceBuilder | None,
) -> UnitOfWorkPortFactory[ModelProviderPort]:
    """Build the core ``ModelProviderPort`` factory: the deployment's hosted providers.

    The adapter reads the hosted-providers store, so it needs the request's Unit
    of Work. Without one (the boot-time shape check) it is built with no service and answers nothing.
    With one, the service comes from ``hosted_provider_service``, the builder
    the API layer passes in, for the reason the membership listener's is passed.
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
    """Build the core ``TelemetryStoragePort`` adapter for one request."""
    return DatabaseTelemetryStorageAdapter(session)


def _feedback_delivery_adapter(session: AsyncSession | None) -> FeedbackDeliveryPort:
    """Build the core ``FeedbackDeliveryPort`` adapter, which needs no session."""
    return ReceiverFeedbackDeliveryAdapter()


def _growth_signal_adapter(session: AsyncSession | None) -> GrowthSignalPort:
    """Build the core ``GrowthSignalPort`` adapter for one request."""
    return NullGrowthSignalAdapter(session)


def _signup_address_adapter(session: AsyncSession | None) -> SignupAddressPort:
    """Build the core address policy, which allows every address."""
    del session
    return NullSignupAddressAdapter()


def _signup_challenge_adapter(session: AsyncSession | None) -> SignupChallengePort:
    """Build the core signup challenge, which asks for no proof."""
    del session
    return NullSignupChallengeAdapter()


def _signup_invite_adapter_factory(
    signup_invite: SignupInvitePortBuilder | None,
) -> UnitOfWorkPortFactory[SignupInvitePort]:
    """Build the core ``SignupInvitePort`` factory: this deployment's own invitation links.

    The reader answers on the request's own Unit of Work. Without one, which is the boot-time
    shape check, no request is in flight to present a token, so the Null Object stands in. With
    one, the reader comes from ``signup_invite``, the builder the API layer passes in for the same
    reason the membership listener's builder is passed.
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
    """Build the core ``UsageSignalPort`` adapter, which holds no state of its own."""
    return NullUsageSignalAdapter()


def _identity_provider_adapter_factory(
    config: GatewayConfig | None,
    membership_listener: MembershipListenerBuilder | None,
) -> UnitOfWorkPortFactory[IdentityProviderPort]:
    """Build the core ``IdentityProviderPort`` factory, bound to this app's ``open_signup`` setting.

    An open signup creates a workspace membership, so the adapter needs the request's Unit of Work too.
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
    """Build the core ``ProviderFilePort`` adapter, which holds no state of its own."""
    return AnyLlmProviderFiles()


def _load_register(selector: str) -> Register:
    """Load the register callable a ``module:callable`` selector names.

    Surrounding whitespace is ignored. A bootstrap module that exists but fails
    to import is reported as its own failure, distinct from a selector naming a
    module that is not there.

    Raises:
        BootstrapError: If the selector is malformed, its module or attribute
            cannot be imported, or the attribute is not callable or is a
            coroutine function.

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
        # An ``async def register`` is callable, so it passes the check above,
        # and calling it only builds a coroutine nobody awaits: every bind and
        # every contribution in it is silently dropped and the gateway serves
        # the plain build. That is the one outcome this whole path exists to
        # prevent, and it is an easy mistake to make when every port method is
        # async, so it is refused by name rather than left to a stray
        # "coroutine was never awaited" warning in the startup log.
        msg = f"Bootstrap {selector!r} is async; the container is built synchronously, so register must be a plain def"
        raise BootstrapError(msg)

    return cast(Register, register)


def _code_execution_adapter_factory(config: GatewayConfig | None) -> PortFactory[CodeExecutionPort]:
    """The core ``CodeExecutionPort`` factory, closed over this app's config.

    Config rather than a session, because which adapter runs the code is a
    deployment setting (``sandbox_provider``) and not a per-request fact. A
    container built without config (the test helper's default) resolves this
    port only to raise, which is louder than quietly picking a backend.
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
    """The core ``FileStoragePort`` factory, closed over this app's config.

    Config rather than a session, because which store holds the bytes is a
    deployment setting (``files_backend``) and not a per-request fact.
    The store is built on first resolve and reused, so the retention sweep
    reclaims bytes through the same store the request path wrote them with, and
    a process that never resolves this port opens no client at all.
    A container built without config resolves this port only to raise, which is
    louder than quietly writing to a directory nobody chose.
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
    """The core ``ContentKeyPort`` factory, closed over this app's config.

    Built on first resolve and reused, so a process holds one KMS client.
    A container built without config resolves this port only to raise.
    """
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


def _rate_limit_store_port_factory(config: GatewayConfig | None) -> PortFactory[RateLimitStorePort]:
    """The core ``RateLimitStorePort`` factory, closed over this app's config.

    Built on first resolve and reused, so every request counts in one store and
    a process holds one connection pool to it.
    A container built without config resolves this port only to raise.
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
    """The core ``AgentModelRecommenderPort`` adapter, a fresh one per resolve.

    No session: which decision model answers is read from the stored routers
    held in memory, never from this request's database. Fresh, because the
    adapter keeps the router it quoted for the call that follows, and a switch
    the operator makes in between must not reprice that call.
    """
    del session
    return DecisionProviderRecommender()


def build_container(
    bootstrap_selector: str | None = None,
    config: GatewayConfig | None = None,
    *,
    membership_listener: MembershipListenerBuilder | None = None,
    hosted_provider_service: HostedProviderServiceBuilder | None = None,
    signup_invite: SignupInvitePortBuilder | None = None,
) -> Container:
    """Build the composition-root container for this deployment.

    Binds the core adapters, then, if a selector is given, lets the bootstrap it
    names rebind ports and contribute routers. With no selector the core
    defaults stand.

    ``membership_listener`` builds the listener the OAuth sign-in adapter's
    organization service notifies. It is a parameter because its builder lives
    in the API layer, which this module cannot import. ``hosted_provider_service``
    builds the service the model provider adapter serves hosted inference from,
    and ``signup_invite`` the reader the signup-invite adapter asks what a
    token still opens, both for the same reason.

    Raises:
        BootstrapError: If the selector is present but blank, or names a
            bootstrap that cannot be loaded.

    """
    container = Container()
    # Core port bindings. A bootstrap may rebind any of these below; unset,
    # these stand and the gateway behaves exactly as it does with no overlay.
    #
    # Billing has no core implementation, so the default is the Null Object:
    # this deployment runs billing-free, holding and charging nothing.
    container.bind(BillingPort, _billing_adapter)
    # Where an account is: the base keeps no record, so the provider country
    # gate reads the request's country alone.
    container.bind(AccountCountryPort, _account_country_adapter)
    # Entitlement: the base grants the capability set it ships, which is
    # currently empty, and reports every overlay-only capability as absent.
    container.bind(EntitlementPort, _entitlement_adapter)
    # Model inference: the base serves a candidate with no BYO credential on
    # one of the deployment's hosted providers, where the operator configured
    # one. Self-hosting is served upstream of this port, not behind it.
    container.bind_with_unit_of_work(ModelProviderPort, _model_provider_adapter_factory(hosted_provider_service))
    # Growth and support-messenger notifications: the base has no vendor of its
    # own, so every lifecycle event is a no-op.
    container.bind(GrowthSignalPort, _growth_signal_adapter)
    container.bind(SignupAddressPort, _signup_address_adapter)
    # Proof a signup came from a person (a CAPTCHA): the base asks for none.
    container.bind(SignupChallengePort, _signup_challenge_adapter)
    # Invitations that prove an address at sign-up: the base reads its own.
    container.bind_with_unit_of_work(SignupInvitePort, _signup_invite_adapter_factory(signup_invite))
    # Settled usage rows: the base reports them to nobody, its usage table
    # being the whole record. Resolved once, when the usage log writer is built.
    container.bind(UsageSignalPort, _usage_signal_adapter)
    # Telemetry storage: the base keeps what the OTLP receiver captures in
    # this deployment's own database, which is where it has always gone. An
    # overlay binds a scale-out store behind the same port.
    container.bind(TelemetryStoragePort, _telemetry_storage_adapter)
    # OAuth sign-in: the base applies this deployment's `open_signup` setting.
    container.bind_with_unit_of_work(
        IdentityProviderPort, _identity_provider_adapter_factory(config, membership_listener)
    )
    # API key format: the base mints the open-source shape and checks every
    # presented key against its own rows. A hosted overlay binds a format that
    # carries a region and a checksum, and routes a key minted elsewhere away.
    container.bind(ApiKeyFormatPort, _api_key_format_adapter)
    # Code execution: the base speaks the published protocol to the backend at
    # ``sandbox_url``, and runs E2B's hosted sandboxes in this process when the
    # deployment asks for them instead. An overlay with its own platform binds
    # a third adapter here and changes nothing above the port.
    container.bind(CodeExecutionPort, _code_execution_adapter_factory(config))
    # Uploaded file bytes: the base writes them to a local directory, an S3
    # bucket or any fsspec filesystem, whichever ``files_backend`` names. An
    # overlay binds a store of its own and changes nothing above the port.
    container.bind(FileStoragePort, _file_storage_port_factory(config))
    # Stored content's data keys: the base wraps them with OTARI_SECRET_KEY, or
    # has AWS KMS make them, whichever ``trace_content_key_backend`` names.
    container.bind(ContentKeyPort, _content_key_port_factory(config))
    # A provider's own files: the base reaches them through any-llm with the
    # credential a request dispatches with. An overlay that must not hand a
    # managed credential to this process binds a transfer of its own.
    container.bind(ProviderFilePort, _provider_file_adapter)
    # Rate-limit counts: the base keeps them in this process, or in Redis
    # where ``rate_limit_store`` asks for one count shared by every replica.
    container.bind(RateLimitStorePort, _rate_limit_store_port_factory(config))
    # A subagent's model: the base puts one choice question to the subagent
    # router switched on in the dashboard, which may be a local one. A
    # hosted overlay binds a recommender of its own behind the same port, at a
    # price of its own, and changes nothing above it: the call is metered and
    # recorded here either way.
    container.bind(AgentModelRecommenderPort, _agent_model_recommender)
    # Feedback: the base forwards each message to the otari.ai intake. The
    # build that runs the intake delivers in its own process instead.
    container.bind(FeedbackDeliveryPort, _feedback_delivery_adapter)
    if config is not None:
        # Asked once, at build, rather than per request: selecting a hosted
        # provider is itself what publishes code execution on ``/v1/tools``, in
        # the playground menu and to the pricing warning, so a missing extra or
        # credential would otherwise be found by a caller, as a 502 on work it
        # was told would run. A deployment that named a sandbox it cannot lease
        # fails to start, the way one that named a bootstrap it cannot load does.
        verify_code_execution_ready(config)

    if bootstrap_selector is None:
        # No selector is a legitimate deployment (the plain open-source one), so
        # it is recorded rather than refused. Worth stating even so: which build
        # a process is running is otherwise invisible until traffic exposes it.
        container.summary = f"no bootstrap, core defaults for {_port_names(container)}"
        logger.debug("Composition root: %s", container.summary)
        return container
    if not bootstrap_selector.strip():
        # A blank-but-present selector is a broken deployment rather than a
        # request for the plain build: something set OTARI_BOOTSTRAP and lost
        # its value. Refusing to boot beats silently running a build nobody
        # chose. (An empty string never reaches here: the config layer reads
        # OTARI_BOOTSTRAP="" as unset, like every other scalar. Whitespace does.)
        msg = "OTARI_BOOTSTRAP is set but blank; unset it to run without a bootstrap"
        raise BootstrapError(msg)

    defaults = dict(container.bindings())
    outcome = _load_register(bootstrap_selector)(container)
    if inspect.isawaitable(outcome):
        # The same silent drop the ``iscoroutinefunction`` guard refuses, by the
        # route that guard cannot see: a callable *object* whose ``__call__`` is
        # ``async def`` is not a coroutine function, so it passes every check
        # above and its body never runs until awaited. Closing the coroutine
        # keeps the refusal from also emitting "was never awaited" at whatever
        # point the garbage collector gets to it.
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
    """Return a port's name for a log line."""
    name: str = getattr(port, "__name__", repr(port))
    return name


def _port_names(container: Container) -> str:
    """Return the bound ports' names, for the startup log."""
    return ", ".join(sorted(_port_name(port) for port, _ in container.bindings()))
