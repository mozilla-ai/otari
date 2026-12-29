import asyncio
import functools
import importlib.util
import logging
from collections.abc import AsyncGenerator, Coroutine
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from fastapi import FastAPI, Request, Response, status
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.routing import APIRoute
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import URL, Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

import any_fetch
import any_search
from gateway import features
from gateway.api.deps import (
    DatabaseSessionOwners,
    app_memory_provider_types,
    build_app_memory_provider_service,
    build_app_memory_service,
    build_budget_service,
    build_deployment_pricing_service,
    build_file_service,
    build_hosted_discovery,
    build_hosted_provider_service,
    build_inference_service,
    build_invitation_cleanup,
    build_invitation_delivery,
    build_invitation_link,
    build_scheduled_catalog_update,
    build_search_tool_refresh,
    build_search_tool_service,
    build_trace_service,
    build_unavailable_model_reporter,
    get_api_key_service,
    get_membership_listener,
    set_config,
)
from gateway.api.error_body import BodyHTTPException, is_openai_error_route, openai_error
from gateway.api.main import (
    register_routers,
    register_worker_routers,
    run_job_settlement_sweeper,
    run_vector_store_ingestion,
)
from gateway.api.mcp_server import McpEndpoint, mount_mcp_server
from gateway.api.request_id import with_request_id
from gateway.api.trace_capture import TraceCaptureMiddleware
from gateway.container import Container, build_container
from gateway.context_propagation import TraceContextPropagationMiddleware
from gateway.core.change_audit import ChangeActorMiddleware
from gateway.core.config import (
    API_KEY_HEADER,
    API_ROOT,
    CONVERSATION_HEADER,
    COST_USD_HEADER,
    DEPLOYMENT_PAID_HEADER,
    PRICING_SOURCE_HEADER,
    REPORT_UNAVAILABLE_FILES_HEADER,
    SPONSORED_HEADER,
    TAGS_HEADER,
    TRACE_CONTENT_HEADER,
    UNAVAILABLE_FILES_HEADER,
    USAGE_UNIT_HEADER,
    USAGE_UNITS_HEADER,
    X_API_KEY_HEADER,
    GatewayConfig,
)
from gateway.core.database import (
    DATABASE_ERRORS,
    create_session,
    describe_database_error,
    dispose_db,
    holds_encrypted_secrets,
    init_db,
    release_session,
    sqlite_database_file,
)
from gateway.core.error_codes import (
    BILLING_URL_HEADER,
    ERROR_CODE_HEADER,
    ERROR_REASON_HEADER,
    INVALID_REQUEST,
    body_fields_of,
    error_code_of,
    error_headers,
)
from gateway.core.feature import CoreFeature, Worker
from gateway.core.heap import keep_heap_settled
from gateway.core.unit_of_work import create_unit_of_work, create_unit_of_work_with_session
from gateway.dashboard import (
    DASHBOARD_PACKAGE_PATH,
    dashboard_fallback,
    get_dashboard_build_id,
    get_dashboard_dir,
)
from gateway.exceptions import TenancyError
from gateway.exceptions.tools_exceptions import DirectToolCallError
from gateway.exceptions.vector_stores_exceptions import VectorDatabaseUnavailableError
from gateway.inflight import InFlightMiddleware, InFlightRegistry
from gateway.log_config import log_plain, logger
from gateway.models.usage import configure_usage_data_location
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.ports.content_key_port import ContentKeyPort
from gateway.ports.file_storage_port import FileStoragePort
from gateway.ports.model_provider_port import ModelProviderPort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.ports.rate_limit_store_port import RateLimitStorePort
from gateway.ports.usage_signal_port import UsageSignalPort
from gateway.rate_limit import RateLimiter, RateLimitGrantMiddleware, RateLimitRules, UserRateLimiter
from gateway.root_page import FAVICON_SVG, ROOT_TUTORIAL_HTML
from gateway.services.alias_service import load_aliases_at_startup, reset_alias_cache, run_alias_refresher
from gateway.services.api_keys import refuse_unusable_declared_secrets
from gateway.services.bootstrap_service import bootstrap_first_api_key
from gateway.services.budgets import run_reservation_sweeper
from gateway.services.catalog import (
    load_served_models_at_startup,
    reset_served_models,
    run_served_model_refresher,
)
from gateway.services.code_execution.container_sweeper import run_sandbox_container_sweeper
from gateway.services.dashboard_session_service import revoke_sessions_on_master_key_change
from gateway.services.feedback import new_feedback_rate_limiter
from gateway.services.files import FileBackends, run_file_sweeper
from gateway.services.inference import (
    close_decision_client,
    configure_closed_models,
    load_stored_country_database_at_startup,
    open_country_database,
    reset_stored_country_database,
    run_idempotency_sweeper,
    run_stored_country_database_refresher,
)
from gateway.services.log_writer import (
    LogWriter,
    TracingLogWriter,
    create_log_writer,
)
from gateway.services.master_key_service import (
    adopt_stored_master_key,
    ensure_master_key,
    load_master_key_hash,
    startup_notice,
)
from gateway.services.model_catalog_service import configure_models_dev_base_url, load_bundled_fallback
from gateway.services.model_discovery_service import (
    reset_discovery_cache,
    run_discovery_refresher,
)
from gateway.services.oauth_service import callback_landing_target
from gateway.services.organizations import ExpiredInvitationCleanup, InvitationDelivery
from gateway.services.policy_store import (
    load_policies_at_startup,
    reset_policy_cache,
    run_policy_refresher,
)
from gateway.services.pricing import load_bundled_index
from gateway.services.pricing_init_service import (
    initialize_pricing_from_config,
    initialize_tool_prices_from_config,
    warn_about_legacy_tool_prices,
    warn_about_unpriced_web_tools,
    warn_if_gateway_tools_lack_pricing,
    warn_if_require_pricing_without_pricing,
)
from gateway.services.pricing_refresh_service import (
    load_persisted_price_snapshot,
    load_stored_models_dev_catalog,
    reset_catalog_refresh_state,
    run_catalog_refresher,
    run_price_snapshot_refresher,
)
from gateway.services.pricing_service import (
    configure_default_pricing,
    configure_provider_types,
    configure_region_parents,
    default_pricing_enabled,
)
from gateway.services.provider_kwargs import (
    configure_hosted_names,
    settle_configured_providers,
    warn_about_ignored_provider_variables,
)
from gateway.services.provider_kwargs import (
    configure_region_parents as configure_kwargs_region_parents,
)
from gateway.services.providers import (
    HostedRegionIndex,
    hosted_implementation,
    load_hosted_names_at_startup,
    load_provider_endpoints_at_startup,
    load_workspace_hosted_access_at_startup,
    new_platform_connect_rate_limiter,
    refuse_unsafe_configured_endpoints,
    reset_hosted_name_index,
    reset_provider_endpoint_cache,
    reset_workspace_hosted_access_cache,
    run_catalog_updater,
    run_hosted_name_refresher,
    run_provider_endpoint_refresher,
    run_workspace_hosted_access_refresher,
)
from gateway.services.rate_limits import load_rate_limit_rules_at_startup, run_rate_limit_refresher
from gateway.services.routing import (
    RoutingService,
    load_agent_recommenders_at_startup,
    reset_agent_recommenders,
    run_agent_recommender_refresher,
)
from gateway.services.runtime_settings_service import apply_overrides_from_db
from gateway.services.secret_box import (
    forget_local_secret_key,
    secret_box_configured,
    secret_key_file_for,
    shares_secret_key,
    use_local_secret_key,
    validate_secret_key,
)
from gateway.services.selector_index_service import forget_selector_index, run_selector_index_refresher
from gateway.services.tenancy.org_provider_key_service import (
    load_org_provider_keys_at_startup,
    reset_org_provider_cache,
    run_org_provider_refresher,
)
from gateway.services.tenancy.organization_guardrail_runner import (
    load_guardrail_runner_at_startup,
    reset_guardrail_runner,
    run_guardrail_runner_refresher,
)
from gateway.services.tool_settings_service import apply_overrides_from_db as apply_tool_overrides_from_db
from gateway.services.tools import (
    SANDBOX_KEY_ENV,
    AttachedMcpServerIndex,
    LegacySearchValues,
    McpToolListings,
    build_web_provider_client,
    load_sandbox_credentials_at_startup,
    register_builtin_fetcher,
    reset_sandbox_credential_cache,
    reset_search_tool_cache,
    run_sandbox_credential_refresher,
    run_search_tool_refresher,
    warn_about_legacy_search_settings,
    warn_about_tool_instances,
)
from gateway.services.traces import RequestTraces, SpanContent, TraceWriter
from gateway.services.usage_and_telemetry import MemoryProviderUsageWriter
from gateway.services.vector_stores import (
    adopt_operator_database_name,
    close_database_clients,
    reset_vector_store_backlog,
    run_vector_store_backlog,
)
from gateway.services.workspace_scope import default_workspace_id
from gateway.types.traces import TraceWrite, WriteResult
from gateway.version import __version__

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

# Every path here must be mounted; a contract test checks.
_PUBLIC_PREFIXES = (f"{API_ROOT}/health",)
# Authenticated by the master key in the body (sign-in) or session cookie (sign-out), so the OpenAPI
# security stamp skips them, but they still get no-store cache headers.
_COOKIE_AUTH_PREFIXES = (f"{API_ROOT}/auth/session",)
# Matched exactly, not by prefix, since a prefix would exempt future routes (``.../password/reset``
# is a prefix of ``.../confirm``).
_UNAUTHENTICATED_PATHS = frozenset(
    {
        f"{API_ROOT}/bootstrap",
        f"{API_ROOT}/invitations/validate",
        f"{API_ROOT}/invitations/accept",
        f"{API_ROOT}/auth/signup",
        f"{API_ROOT}/auth/verify-email",
        f"{API_ROOT}/auth/resend-verification",
        f"{API_ROOT}/auth/password/reset",
        f"{API_ROOT}/auth/password/reset/confirm",
        # Unauthenticated because they are how a credential-less caller obtains a session (the
        # signed assertion is the credential).
        f"{API_ROOT}/auth/webauthn/authenticate/options",
        f"{API_ROOT}/auth/webauthn/authenticate",
        # Both halves are unauthenticated since they obtain a session; spelled with the path
        # parameter because the generated document keys them so.
        f"{API_ROOT}/auth/oauth/{{provider}}/authorize",
        f"{API_ROOT}/auth/oauth/{{provider}}/callback",
    }
)

# Consent POST shares the authorization URL but still requires a signed-in identity.
_UNAUTHENTICATED_OPERATIONS = frozenset(
    {
        ("get", f"{API_ROOT}/oauth/apps/authorize"),
        ("get", f"{API_ROOT}/oauth/apps/clients"),
        ("post", f"{API_ROOT}/oauth/apps/token"),
        ("post", f"{API_ROOT}/oauth/apps/revoke"),
        ("post", f"{API_ROOT}/oauth/apps/register"),
    }
)
# Headers the official OpenAI and Anthropic JS SDKs add to every request, so a
# browser app built on either (dangerouslyAllowBrowser) passes the preflight.
# Named one by one rather than allowing every header, which would let a browser
# send the trace-context headers too (see accept_incoming_trace_context).
_SDK_CORS_HEADERS = (
    "anthropic-beta",
    "anthropic-dangerous-direct-browser-access",
    "anthropic-version",
    "x-stainless-arch",
    "x-stainless-custom-poll-interval",
    "x-stainless-helper",
    "x-stainless-helper-method",
    "x-stainless-lang",
    "x-stainless-os",
    "x-stainless-package-version",
    "x-stainless-poll-helper",
    "x-stainless-retry-count",
    "x-stainless-runtime",
    "x-stainless-runtime-version",
    "x-stainless-timeout",
)


@dataclass(frozen=True)
class _LifespanWorker:
    name: str
    start: Callable[..., Coroutine[Any, Any, None] | None]
    reset: Callable[[], None] | None = None
    in_app: bool = False

    def begin(
        self, config: GatewayConfig, container: Container, app: FastAPI | None
    ) -> Coroutine[Any, Any, None] | None:
        """The worker's coroutine for this config, or None."""
        if self.in_app:
            return self.start(config, container, app)
        return self.start(config, container)


def _start_reservation_sweeper(config: GatewayConfig, _container: Container) -> Coroutine[Any, Any, None] | None:
    if config.budget_reservation_sweep_interval_sec <= 0:
        return None
    return run_reservation_sweeper(
        config.budget_reservation_sweep_interval_sec,
        batch_size=config.budget_reservation_sweep_batch,
        retention_sec=config.budget_reservation_retention_sec,
    )


def _resolve_file_store(config: GatewayConfig, container: Container) -> FileStoragePort | None:
    """A store that cannot be built stops boot while the API is on; with it off the deployment
    starts and says so.
    """
    try:
        return container.resolve(FileStoragePort, None)
    except ValueError as exc:
        if config.files_api_enabled:
            raise
        logger.warning(
            "The files API is off and the files backend cannot be built, so stored file references will not "
            "resolve and the file sweep cannot reclaim expired or deleted files: %s",
            exc,
        )
        return None


def _resolve_trace_content(config: GatewayConfig, container: Container) -> SpanContent:
    """Keys that cannot be built stop the boot while content is kept; with content off the
    deployment starts and says so.
    """
    try:
        return SpanContent(container.resolve(ContentKeyPort, None))
    except (ValueError, ImportError) as exc:
        if config.trace_content_enabled:
            raise
        logger.warning("Trace content keys cannot be built, so stored trace content will read back empty: %s", exc)
        return SpanContent.disabled()


async def _check_trace_content(content: SpanContent) -> None:
    failure = await content.check()
    if failure is None:
        logger.info("Trace content keys passed their startup check")
        return
    logger.error(
        "Trace content keys failed their startup check, so no session content is kept until they work (%s: %s)",
        failure.reason,
        failure,
    )


def _start_file_sweeper(config: GatewayConfig, container: Container) -> Coroutine[Any, Any, None] | None:
    """The files API setting does not stop it: each stored file still owes the deletion its expiry
    promised. Sweeps through the same store the request path writes to.
    """
    if config.files_sweep_interval_sec <= 0:
        return None
    try:
        storage = container.resolve(FileStoragePort, None)
    except ValueError:
        return None
    backends = FileBackends(storage=storage, provider_files=container.resolve(ProviderFilePort, None))
    return run_file_sweeper(config.files_sweep_interval_sec, lambda uow: build_file_service(uow, backends, config))


async def _warn_about_unreclaimed_files(
    config: GatewayConfig, storage: FileStoragePort | None, provider_files: ProviderFilePort | None
) -> None:
    if config.files_sweep_interval_sec > 0 or storage is None or provider_files is None:
        return
    backends = FileBackends(storage=storage, provider_files=provider_files)
    try:
        async with create_unit_of_work() as uow:
            waiting = await build_file_service(uow, backends, config).has_reclaimable()
    except DATABASE_ERRORS as exc:
        logger.warning("Could not check for files waiting to be reclaimed: %s", describe_database_error(exc))
        return
    if waiting:
        logger.warning(
            "Expired or deleted files, or stale provider copy rows, are waiting to be reclaimed, but "
            "files_sweep_interval_sec is 0, so nothing will reclaim them. Set it above 0, or remove them yourself."
        )


def _start_idempotency_sweeper(config: GatewayConfig, _container: Container) -> Coroutine[Any, Any, None]:
    """Return the idempotency record sweep, which runs even while the header is ignored so stored records expire."""
    return run_idempotency_sweeper(
        config.idempotency_sweep_interval_sec, lambda uow: build_inference_service(uow, config)
    )


def _start_job_settlement_sweeper(config: GatewayConfig, container: Container) -> Coroutine[Any, Any, None]:
    return run_job_settlement_sweeper(config.job_settlement_sweep_interval_sec, config, container)


def _records_traces(enabled_features: tuple[CoreFeature, ...]) -> bool:
    return any(feature.name == "traces" for feature in enabled_features)


def _build_trace_writer(config: GatewayConfig, content: SpanContent) -> TraceWriter:

    async def store(batch: tuple[TraceWrite, ...]) -> WriteResult:
        async with create_unit_of_work_with_session() as (session, uow):
            return await build_trace_service(uow, content, DatabaseSessionOwners(session)).write(batch)

    return TraceWriter(
        store,
        max_queued_spans=config.trace_queue_max_spans,
        batch_spans=config.trace_flush_max_spans,
        interval_s=config.trace_flush_interval_s,
        write_timeout_s=config.trace_write_timeout_s,
        shutdown_s=config.trace_shutdown_flush_s,
    )


def _start_container_sweeper(config: GatewayConfig, _container: Container) -> Coroutine[Any, Any, None] | None:
    if not config.sandbox_configured() or config.sandbox_container_idle_ttl_sec <= 0:
        return None
    return run_sandbox_container_sweeper()


async def _warn_about_legacy_tool_grants(config: GatewayConfig) -> None:
    try:
        async with create_unit_of_work() as uow:
            await get_api_key_service(uow).warn_about_legacy_tool_grants(config)
    except Exception as exc:
        logger.warning("Could not check for deprecated search tool grants: %s", describe_database_error(exc))


async def _report_hosted_providers_config(config: GatewayConfig) -> None:
    """Read at boot rather than at config load, because both answers are in the database. Names
    only, never a key; an endpoint the SSRF gate rejects fails the start.
    """
    if not config.hosted_providers:
        return
    # A failed start, as a misconfigured entry fails the config load: the
    # gateway would otherwise serve on an endpoint a stored provider is refused.
    await refuse_unsafe_configured_endpoints(config)
    try:
        async with create_unit_of_work() as uow:
            audit = await build_hosted_provider_service(uow, config=config).audit_config()
    except Exception as exc:
        logger.warning("Could not audit hosted_providers against the database: %s", describe_database_error(exc))
        return
    for provider in audit.shadowed:
        logger.warning(
            "hosted_providers.%s in the configuration is shadowed by a stored hosted provider of the same name, "
            "which serves instead. Delete the stored provider on the Hosted providers page to serve the "
            "configured one.",
            provider,
        )
    for provider, organization_id in audit.unknown_restrictions.items():
        logger.warning(
            "hosted_providers.%s is restricted to organization %s, which does not exist here, so no "
            "organization is served on it.",
            provider,
            organization_id,
        )


async def _move_deployment_providers(config: GatewayConfig) -> None:
    """Each provider is asked for its models here, so the first start after an upgrade waits on each
    up to the discovery timeout.
    """
    try:
        async with create_unit_of_work() as uow:
            report = await build_hosted_provider_service(uow, config=config).migrate_deployment_providers(apply=True)
    except Exception as exc:
        logger.error(
            "Could not move the deployment providers onto hosted providers: %s; "
            "review the move on the Hosted providers page.",
            describe_database_error(exc),
        )
        return
    moved = [row.instance for row in report.rows if row.source_removed]
    if moved:
        logger.info("Moved %d deployment provider(s) onto hosted providers: %s", len(moved), ", ".join(moved))
    for row in report.rows:
        if not row.source_removed:
            logger.error(
                "Deployment provider '%s' was not moved onto a hosted provider (%s), so it serves nothing: %s",
                row.instance,
                row.outcome,
                row.detail or (row.notes[-1] if row.notes else "review the move on the Hosted providers page."),
            )


async def _serve_models_defaults_price(config: GatewayConfig) -> None:
    """For default pricing switched on in config.yml or the environment after a provider was added,
    which no settings change announces.
    """
    if not default_pricing_enabled():
        return
    try:
        async with create_unit_of_work() as uow:
            served = await build_hosted_provider_service(uow, config=config).serve_models_defaults_price()
    except Exception as exc:
        logger.error("Could not serve the hosted models default pricing prices: %s", describe_database_error(exc))
        return
    for provider, models in served.items():
        logger.info("Serving %d model(s) of %s at default rates", len(models), provider)


async def _import_configured_providers(config: GatewayConfig) -> None:
    """The ``providers:`` block is deprecated: an entry is read once with ``${VAR}`` as resolved
    now, and an entry a hosted provider cannot hold keeps serving from config.yml. An entry declaring
    ``routing_locality`` is never offered for the copy, since a routing policy's ``eligibility`` reads
    the locality from that entry.
    """
    if not config.providers or not config.import_configured_providers:
        return
    pinned = sorted(name for name, entry in config.providers.items() if "routing_locality" in entry)
    for name in pinned:
        logger.info(
            "providers.%s keeps serving from config.yml because it declares routing_locality.",
            name,
        )
    offered = {name: entry for name, entry in config.providers.items() if name not in pinned}
    if not offered:
        return
    try:
        async with create_unit_of_work() as uow:
            imports = await build_hosted_provider_service(uow, config=config).import_configured_providers(offered)
    except Exception as exc:
        logger.error(
            "Could not copy the config.yml providers onto hosted providers: %s; they keep serving from config.yml.",
            describe_database_error(exc),
        )
        return
    for name in (*imports.imported, *imports.already):
        config.providers.pop(name, None)
    if imports.imported:
        logger.info(
            "Copied %d config.yml provider(s) onto hosted providers: %s",
            len(imports.imported),
            ", ".join(imports.imported),
        )
    for name in (*imports.imported, *imports.already):
        logger.warning(
            "providers.%s in config.yml is served as a hosted provider and no longer read; remove it from config.yml "
            "and manage it on the Hosted providers page.",
            name,
        )
    for name, reason in imports.kept.items():
        logger.warning(
            "providers.%s keeps serving from config.yml because %s. The providers: block is deprecated; add the "
            "provider on the Hosted providers page instead.",
            name,
            reason,
        )


# Each ``start`` resolves its refresher by name when the lifespan runs; each ``reset`` binds the
# function object at import.
_LIFESPAN_WORKERS: tuple[_LifespanWorker, ...] = (
    _LifespanWorker("alias", lambda _config, _container: run_alias_refresher(), reset_alias_cache),
    _LifespanWorker("policy", lambda _config, _container: run_policy_refresher(), reset_policy_cache),
    _LifespanWorker(
        "organization provider key",
        lambda _config, _container: run_org_provider_refresher(),
        reset_org_provider_cache,
    ),
    _LifespanWorker(
        "provider endpoint",
        lambda _config, _container: run_provider_endpoint_refresher(),
        reset_provider_endpoint_cache,
    ),
    _LifespanWorker(
        "workspace hosted provider access",
        lambda _config, _container: run_workspace_hosted_access_refresher(),
        reset_workspace_hosted_access_cache,
    ),
    _LifespanWorker(
        "hosted provider name", lambda config, _container: run_hosted_name_refresher(config), reset_hosted_name_index
    ),
    _LifespanWorker(
        "subagent router",
        lambda _config, _container: run_agent_recommender_refresher(),
        reset_agent_recommenders,
    ),
    # Holds constructed vendor clients, so its tick rebuilds only what a write moved and its reset
    # gives the threads back as well as dropping what was built.
    _LifespanWorker(
        "organization guardrail",
        lambda _config, _container: run_guardrail_runner_refresher(),
        reset_guardrail_runner,
    ),
    _LifespanWorker(
        "search tool",
        lambda config, _container: run_search_tool_refresher(build_search_tool_refresh(config)),
        reset_search_tool_cache,
    ),
    _LifespanWorker(
        "sandbox credential",
        lambda _config, _container: run_sandbox_credential_refresher(),
        reset_sandbox_credential_cache,
    ),
    _LifespanWorker(
        "attached MCP server",
        lambda _config, _container: AttachedMcpServerIndex.run_refresher(),
        AttachedMcpServerIndex.reset,
    ),
    # No reset: the stored rules live on the config, which the startup load rebuilds.
    _LifespanWorker("rate limit rule", lambda config, _container: run_rate_limit_refresher(config)),
    # Not run where client_country_database is set: that file wins, and the stored one is not read.
    _LifespanWorker(
        "stored country file",
        lambda config, _container: (
            run_stored_country_database_refresher() if config.client_country_database is None else None
        ),
        reset_stored_country_database,
    ),
    _LifespanWorker("price snapshot", lambda _config, _container: run_price_snapshot_refresher()),
    # Started whatever ``pricing_refresh`` says, because that policy is
    # runtime-settable and each tick re-reads it.
    _LifespanWorker(
        "catalog update",
        lambda config, _container: run_catalog_updater(config, build_scheduled_catalog_update(config)),
    ),
    # Started whatever ``model_cache_ttl_seconds`` says, for the same reason.
    # Gating on it would strand the gateway: the TTL is runtime-settable, and
    # raising it from 0 flips every read onto a cache nothing then fills.
    _LifespanWorker(
        "model discovery",
        lambda config, _container: run_discovery_refresher(config, hosted=build_hosted_discovery(config)),
        reset_discovery_cache,
    ),
    _LifespanWorker("served model", lambda _config, _container: run_served_model_refresher(), reset_served_models),
    _LifespanWorker(
        "models.dev catalog", lambda config, _container: run_catalog_refresher(config), reset_catalog_refresh_state
    ),
    _LifespanWorker(
        "catalog selectors",
        lambda config, container: run_selector_index_refresher(
            config, lambda session, uow: container.resolve(ModelProviderPort, session, uow=uow)
        ),
        forget_selector_index,
    ),
    # Not a cache reload: this returns leaked budget holds, so a user whose single request leaked
    # does not hold against their budget forever.
    _LifespanWorker("budget reservation sweep", _start_reservation_sweeper),
    _LifespanWorker("file retention sweep", _start_file_sweeper),
    # The provider reclaims a held sandbox on its own timer; this drops the
    # rows that named it once nobody can resume them.
    _LifespanWorker("sandbox container sweep", _start_container_sweeper),
    _LifespanWorker("idempotency sweep", _start_idempotency_sweeper),
    # A provider bills a video or a batch whether or not anyone reads it back, so this bills the ones nobody does.
    _LifespanWorker("job settlement sweep", _start_job_settlement_sweeper),
    _LifespanWorker(
        "invitation email",
        lambda config, _container: InvitationDelivery.poll(lambda uow: build_invitation_delivery(uow, config)),
    ),
    _LifespanWorker(
        "invitation cleanup",
        lambda _config, _container: ExpiredInvitationCleanup.poll(build_invitation_cleanup),
    ),
    # In every process that serves metrics, so the counts are there with ingestion off or no worker running.
    _LifespanWorker(
        "vector store backlog",
        lambda config, _container: run_vector_store_backlog(config) if config.enable_metrics else None,
        reset_vector_store_backlog,
    ),
    # Turns files attached to vector stores into chunks in the tenant's database.
    _LifespanWorker(
        "vector store ingestion",
        lambda config, _container, app: (
            run_vector_store_ingestion(config, app) if config.vector_store_ingestion_enabled else None
        ),
        in_app=True,
    ),
)


def _start_lifespan_workers(
    config: GatewayConfig, container: Container, app: FastAPI | None = None, *, in_app: bool | None = None
) -> list[tuple[asyncio.Task[None], _LifespanWorker]]:
    return [
        (asyncio.create_task(coroutine), worker)
        for worker in _LIFESPAN_WORKERS
        if (in_app is None or worker.in_app == in_app)
        and (coroutine := worker.begin(config, container, app)) is not None
    ]


def _operation_id(route: APIRoute) -> str:
    """The id is the generated SDK's method name, so tag and handler name are published contract;
    colliding routes need their own ``name``.
    """
    if not route.tags:
        return route.name
    tag = route.tags[0]
    return f"{getattr(tag, 'value', tag)}-{route.name}"


def _under(path: str, prefixes: tuple[str, ...]) -> bool:
    """Compared on the segment boundary, not a byte prefix; an error fails open, shipping an
    authenticated response without ``no-store``.
    """
    return any(path == prefix or path.startswith(f"{prefix}/") for prefix in prefixes)


# Paths here set their own Cache-Control at the route, so the middleware only fills one in when it
# is missing.
_CACHEABLE_PATHS = ("/favicon.svg",)
# Vite stamps a content hash into every /assets filename, so a given URL is immutable; StaticFiles
# does not set Cache-Control on its own.
_CACHEABLE_PREFIXES = ("/assets/",)
# Names are stable rather than content-hashed, so they get a day of caching, not the immutable year
# /assets gets.
_SHORT_CACHE_PREFIXES = ("/pwa/", "/fonts/")


_CORS_ALLOW_HEADERS = (
    "Content-Type",
    "Authorization",
    API_KEY_HEADER,
    X_API_KEY_HEADER,
    TAGS_HEADER,
    CONVERSATION_HEADER,
    REPORT_UNAVAILABLE_FILES_HEADER,
    TRACE_CONTENT_HEADER,
    "Otari-Region",
    *_SDK_CORS_HEADERS,
)
# A speech response carries its cost on headers, and a completion says who paid
# for it, which a browser on another origin reads only when they are exposed.
_CORS_EXPOSE_HEADERS = (
    BILLING_URL_HEADER,
    COST_USD_HEADER,
    DEPLOYMENT_PAID_HEADER,
    ERROR_CODE_HEADER,
    ERROR_REASON_HEADER,
    PRICING_SOURCE_HEADER,
    SPONSORED_HEADER,
    UNAVAILABLE_FILES_HEADER,
    USAGE_UNIT_HEADER,
    USAGE_UNITS_HEADER,
    # The scope a refused key lacks, which a browser client cannot read unexposed.
    "WWW-Authenticate",
)
# Each takes an API key (or, for the OAuth app token exchange, a code and its verifier), and none
# takes a session or changes the deployment.
_INFERENCE_CORS_PATHS = frozenset(
    {
        f"{API_ROOT}/chat/completions",
        f"{API_ROOT}/responses",
        f"{API_ROOT}/messages",
        f"{API_ROOT}/messages/count_tokens",
        f"{API_ROOT}/embeddings",
        f"{API_ROOT}/rerank",
        f"{API_ROOT}/moderations",
        f"{API_ROOT}/models",
        f"{API_ROOT}/search",
        f"{API_ROOT}/fetch",
        f"{API_ROOT}/tools",
        f"{API_ROOT}/oauth/apps/token",
        f"{API_ROOT}/oauth/apps/revoke",
        f"{API_ROOT}/oauth/apps/register",
    }
)
_INFERENCE_CORS_PREFIXES = (
    f"{API_ROOT}/audio/",
    f"{API_ROOT}/images/",
    f"{API_ROOT}/models/",
    f"{API_ROOT}/search/",
    f"{API_ROOT}/fetch/",
)
# Under the model list's prefix but for the operator alone, so a page never needs them.
_INFERENCE_CORS_OPERATOR_PATHS = frozenset({f"{API_ROOT}/models/discoverable", f"{API_ROOT}/models/metadata"})


class ScopedCORSMiddleware:
    """One policy per request, since stacked credentialed middleware could add ``Allow-Credentials``
    to a response opened to any origin.
    """

    def __init__(self, app: ASGIApp, *, allow_origins: list[str], inference_origins: list[str]) -> None:
        self.app = app
        self.deployment = (
            CORSMiddleware(
                app,
                allow_origins=allow_origins,
                allow_credentials="*" not in allow_origins,
                # An overlay mounts its own routes behind this same app, so the list has to cover
                # every method those routes use. A workspace's web-search config is PUT.
                allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                allow_headers=_CORS_ALLOW_HEADERS,
                expose_headers=_CORS_EXPOSE_HEADERS,
            )
            if allow_origins
            else None
        )
        self.inference = (
            CORSMiddleware(
                app,
                allow_origins=inference_origins,
                allow_credentials=False,
                allow_methods=["GET", "POST", "OPTIONS"],
                # Any header: with no credentials a header grants a page nothing it
                # could not send from curl, while one a client adds that is missing
                # here fails its preflight and so the whole request.
                allow_headers=["*"],
                expose_headers=_CORS_EXPOSE_HEADERS,
            )
            if inference_origins
            else None
        )
        self.listed = frozenset(allow_origins) - {"*"}
        # A wildcard deployment policy already answers every origin on every path,
        # without credentials, so the narrower one would only take access away.
        self.everyone = "*" in allow_origins

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        policy = self.deployment
        if (
            self.inference is not None
            and not self.everyone
            and scope["type"] == "http"
            and _is_inference_path(scope["path"])
            and Headers(scope=scope).get("origin") not in self.listed
        ):
            policy = self.inference
        await (policy or self.app)(scope, receive, send)


def _is_inference_path(path: str) -> bool:
    if path in _INFERENCE_CORS_OPERATOR_PATHS:
        return False
    return path in _INFERENCE_CORS_PATHS or path.startswith(_INFERENCE_CORS_PREFIXES)


class SecurityHeadersMiddleware:
    """Pure ASGI rather than ``BaseHTTPMiddleware``, which relays every response chunk through its
    own stream.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = URL(scope=scope).path

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                # Optional in ASGI, and ``MutableHeaders`` needs the list to exist.
                message.setdefault("headers", [])
                _add_security_headers(MutableHeaders(scope=message), path, message["status"])
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _add_security_headers(headers: MutableHeaders, path: str, status_code: int) -> None:
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if _under(path, _PUBLIC_PREFIXES):
        return
    # A cacheable path's policy describes its content, so it applies only to a
    # response that carries any: an error under it is a fact about right now.
    serves_content = status_code < 400
    if serves_content and path.startswith(_CACHEABLE_PREFIXES):
        headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
    elif serves_content and (path in _CACHEABLE_PATHS or path.startswith(_SHORT_CACHE_PREFIXES)):
        headers.setdefault("Cache-Control", "public, max-age=86400")
    else:
        # A route may let the signed-in browser alone keep what it served (an MCP server's logo), never a shared cache.
        own = headers.get("Cache-Control", "")
        if not (serves_content and own.startswith("private, max-age=")):
            headers["Cache-Control"] = "private, no-store, no-cache"
        vary_values = {part.strip() for part in headers.get("Vary", "").split(",") if part.strip()}
        vary_values.add("Authorization")
        headers["Vary"] = ", ".join(sorted(vary_values))


def _validate_metrics_support(config: GatewayConfig) -> None:
    """Without the optional ``prometheus-client`` metrics are no-ops, so ``/metrics`` would return
    an empty body that looks like a broken exporter.
    """
    if not config.enable_metrics:
        if config.metrics_require_api_key:
            logger.warning("metrics_require_api_key is set but enable_metrics is not, so /metrics is not served")
        return

    from gateway.metrics import PROMETHEUS_AVAILABLE

    if not PROMETHEUS_AVAILABLE:
        msg = (
            "enable_metrics is set but prometheus-client is not installed. "
            "Install it with: pip install gateway[metrics]"
        )
        raise ValueError(msg)


def _validate_client_country_database(config: GatewayConfig) -> None:
    if config.client_country_database is not None:
        open_country_database(config.client_country_database)


def install_rate_limits(app: FastAPI, config: GatewayConfig) -> None:
    """The gateway always holds the rules, because the dashboard can add one at runtime."""
    store: RateLimitStorePort | None = app.state.container.resolve(RateLimitStorePort, None)
    app.state.rate_limit_store = store
    rpm = config.rate_limit_rpm
    app.state.rate_limiter = UserRateLimiter(store, rpm) if store is not None and rpm is not None else None
    app.state.rate_limit_rules = RateLimitRules(store, config) if store is not None else None


def _validate_rate_limit_store(config: GatewayConfig) -> None:
    """Falling back to counting per process would quietly multiply the limit by the number of
    replicas, which a shared store exists to prevent.
    """
    if config.rate_limit_store != "redis":
        return
    if not config.rate_limit_redis_url:
        msg = "rate_limit_store is 'redis' but rate_limit_redis_url is not set"
        raise ValueError(msg)
    if importlib.util.find_spec("redis") is None:
        msg = "rate_limit_store is 'redis' but redis is not installed. Install it with: pip install gateway[redis]"
        raise ValueError(msg)


def _validate_memory_service(config: GatewayConfig) -> None:
    """Refuse a memory service, or a gateway handing work to one, that could not tell its callers from anyone else."""
    if not (config.memory_engine or config.memory_service_url):
        return
    if not config.memory_enabled:
        msg = "memory_service_url and the memory service need memory_enabled"
        raise ValueError(msg)
    if config.memory_engine and config.memory_service_url:
        msg = "The memory service ranks in its own process; unset memory_service_url on it"
        raise ValueError(msg)
    if not config.memory_service_token:
        msg = "memory_service_url and the memory service need memory_service_token"
        raise ValueError(msg)
    if len(config.memory_service_token) < MEMORY_SERVICE_TOKEN_MIN_LENGTH:
        msg = f"memory_service_token must be at least {MEMORY_SERVICE_TOKEN_MIN_LENGTH} characters"
        raise ValueError(msg)
    _refuse_shared_secret("memory_service_token", config.memory_service_token, config)


MEMORY_SERVICE_TOKEN_MIN_LENGTH = 32


def _refuse_shared_secret(name: str, value: str, config: GatewayConfig) -> None:
    if value == config.master_key:
        msg = f"{name} must differ from the master key"
        raise ValueError(msg)
    if shares_secret_key(value):
        msg = f"{name} must differ from every OTARI_SECRET_KEY key"
        raise ValueError(msg)


def _validate_provider_account_pepper(config: GatewayConfig, advisory_level: int = logging.WARNING) -> None:
    """A missing pepper only warns so a first run needs no invented secret; sharing a value with
    another secret would let one leak expose the other and tie their rotations.
    """
    makes_copies = config.files_api_enabled and config.files_provider_upload_enabled
    if not makes_copies:
        return
    pepper = config.provider_account_pepper
    if pepper is None:
        logger.log(
            advisory_level,
            "OTARI_PROVIDER_ACCOUNT_PEPPER is unset, so provider copies of attached files are off: a request that "
            "asks a provider's own code execution to run over an attached file is refused. Set it to a random "
            "value of at least 32 characters (for example `otari gen-provider-account-pepper`) to turn them on.",
        )
        config.files_provider_upload_enabled = False
        return
    _refuse_shared_secret("OTARI_PROVIDER_ACCOUNT_PEPPER", pepper, config)


def _validate_provider_user_identifier_key(config: GatewayConfig, advisory_level: int = logging.WARNING) -> None:
    """A missing key only warns: refusing to start would take down every deployment that upgrades
    without one.
    """
    key = config.provider_user_identifier_key
    if key is None:
        logger.log(
            advisory_level,
            "OTARI_PROVIDER_USER_IDENTIFIER_KEY, which keys the opaque end-user id sent to providers so it cannot "
            "be matched to a guessed user, is unset; set it to a random value of at least 32 characters (for "
            "example `openssl rand -hex 32`), different from the master key and OTARI_SECRET_KEY.",
        )
        return
    _refuse_shared_secret("OTARI_PROVIDER_USER_IDENTIFIER_KEY", key, config)


async def apply_declared_access(config: GatewayConfig, session: "AsyncSession", key_format: ApiKeyFormatPort) -> None:
    """Runs on every start so a budget or key removed from config.yml stops being marked declared;
    an unappliable declaration stops the gateway.
    """
    # Only when a key is declared: resolving can create the default workspace on a schema built without Alembic.
    workspace_id = await default_workspace_id(session) if config.api_keys else None
    budgets = build_budget_service(session)
    await budgets.apply_declared_access(
        config.budgets, config.api_keys, workspace_id=workspace_id, fingerprint=key_format.fingerprint
    )
    if config.budgets or config.api_keys:
        logger.info(
            "Applied %d declared budget(s) and %d declared API key(s) from config",
            len(config.budgets),
            len(config.api_keys),
        )


# httpx and provider SDK timeouts can absorb ``CancelledError``, so the wait is bounded to avoid
# hanging uvicorn shutdown.
_REFRESHER_STOP_TIMEOUT_SECONDS = 5.0


def _log_abandoned_refresher(name: str) -> None:
    logger.warning(
        "%s did not stop within %.0fs; abandoning it so shutdown can finish",
        name,
        _REFRESHER_STOP_TIMEOUT_SECONDS,
    )


def _log_refresher_stop(task: asyncio.Task[None], name: str) -> None:
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning("%s stopped with an unexpected error", name, exc_info=error)


def _stopped_badly(task: asyncio.Task[None]) -> bool:
    return not task.done() or (not task.cancelled() and task.exception() is not None)


def _reset_worker_cache(worker: _LifespanWorker) -> None:
    """Each reset is another module's code with no shared error type, and the log writer, pooled
    clients and engine still need closing after it.
    """
    if worker.reset is None:
        return
    try:
        worker.reset()
    except Exception:
        logger.warning("%s cache reset failed at shutdown", worker.name, exc_info=True)


async def _stop_refreshers(refreshers: list[tuple[asyncio.Task[None], str]]) -> None:
    """``asyncio.wait`` rather than ``await task``: it takes a timeout and reports outcomes, so a
    refresher that died unexpectedly is logged instead of aborting shutdown.
    """
    if not refreshers:
        return
    for task, _name in refreshers:
        task.cancel()
    done, pending = await asyncio.wait(
        {task for task, _name in refreshers},
        timeout=_REFRESHER_STOP_TIMEOUT_SECONDS,
    )
    for task, name in refreshers:
        if task in pending:
            _log_abandoned_refresher(name)
        elif task in done:
            _log_refresher_stop(task, name)


async def _run_feature_worker(name: str, worker: Worker, config: GatewayConfig) -> None:
    """Refreshers catch their own errors; a feature worker is another feature's code and may not, so
    the error is handled here once.
    """
    try:
        await worker(config)
    except Exception:
        logger.exception("%s worker stopped with an unexpected error and will not run again", name)


async def _is_first_start(config: GatewayConfig) -> bool:
    if config.master_key:
        return False
    try:
        async with create_session() as session:
            return await load_master_key_hash(session) is None
    except DATABASE_ERRORS:
        return False


async def _use_local_secret_key(config: GatewayConfig) -> None:
    """Generated on first run only: if the database holds encrypted credentials and the file is
    gone, startup stops; PostgreSQL is skipped.
    """
    database_file = sqlite_database_file(config.database_url)
    if database_file is None or secret_box_configured():
        return
    key_file = secret_key_file_for(database_file)
    use_local_secret_key(key_file, may_generate=key_file.exists() or not await holds_encrypted_secrets())


class _GatewayApp(FastAPI):
    def setup(self) -> None:
        self._openapi_body: tuple[dict[str, Any], str, bytes] | None = None
        if self.openapi_url:
            # Before FastAPI's own route for it, which encodes the whole schema again on every read.
            self.add_route(self.openapi_url, self._serve_openapi, include_in_schema=False)
        super().setup()

    async def _serve_openapi(self, request: Request) -> Response:
        root_path = request.scope.get("root_path", "").rstrip("/") if self.root_path_in_servers else ""
        schema = self.openapi()
        if (last := self._openapi_body) is None or last[0] is not schema or last[1] != root_path:
            served = schema
            if root_path and root_path not in {server.get("url") for server in schema.get("servers", [])}:
                served = {**schema, "servers": [{"url": root_path}, *schema.get("servers", [])]}
            last = self._openapi_body = (schema, root_path, bytes(JSONResponse(served).body))
        return Response(last[2], media_type="application/json")


def _create_lifespan(*, worker_only: bool = False) -> Callable[[FastAPI], Any]:

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        config: GatewayConfig = app.state.config
        app.state.app_worker_tasks = []

        def ingestion_ended(task: asyncio.Task[None]) -> None:
            logger.error(
                "Vector store ingestion stopped; this process ingests nothing until it is restarted (%s)",
                "cancelled" if task.cancelled() else type(task.exception()).__name__,
            )
            if (notify := getattr(app.state, "on_ingestion_ended", None)) is not None:
                notify()

        app.state.automatic_router = None
        configure_default_pricing(config.default_pricing)
        configure_closed_models(
            providers=config.closed_model_providers,
            closed_families=config.closed_model_families,
            open_families=config.closed_model_open_families,
        )
        configure_models_dev_base_url(config.models_dev_base_url)
        # Reads ``config.providers`` on every call so a dashboard-added provider is priced under its
        # dispatch implementation.
        configure_provider_types(
            lambda name: config.provider_pricing_implementation(name) or hosted_implementation(name)
        )
        configure_hosted_names(hosted_implementation)
        configure_region_parents(HostedRegionIndex.parent_of)
        configure_kwargs_region_parents(HostedRegionIndex.parent_of)
        configure_usage_data_location(HostedRegionIndex.data_location_of)
        log_writer: LogWriter
        workers: list[tuple[asyncio.Task[None], _LifespanWorker]] = []
        feature_workers: list[tuple[asyncio.Task[None], str]] = []
        init_db(config)
        await _use_local_secret_key(config)
        if (
            config.trace_content_enabled
            and config.trace_content_key_backend == "secret_key"
            and not secret_box_configured()
        ):
            logger.warning(
                "OTARI_TRACE_CONTENT_ENABLED is on but OTARI_SECRET_KEY is not set, so no trace content is kept"
            )
        advisory_level = logging.DEBUG if await _is_first_start(config) else logging.WARNING
        _validate_provider_user_identifier_key(config, advisory_level)
        # On a session of its own, committed before the startup session below opens, so SQLite's one
        # writer is never held twice.
        async with create_session() as session:
            await apply_declared_access(config, session, app.state.container.resolve(ApiKeyFormatPort, session))
        async with create_session() as session:
            await apply_overrides_from_db(config, session)
            # The bundled catalog is several MB of JSON: build its prices here,
            # off the event loop, so no request waits on them.
            await asyncio.to_thread(load_bundled_index)
            _validate_provider_account_pepper(config, advisory_level)
            await load_persisted_price_snapshot(session)
            await load_stored_models_dev_catalog(session)
            await asyncio.to_thread(load_bundled_fallback)
            # The legacy search values are read first, to tell a file value from a stored one.
            legacy_search_from_file = LegacySearchValues.in_effect(config)
            stored_tool_settings = await apply_tool_overrides_from_db(config, session)
            # On a session of its own once this one has handed its connection back, so startup holds
            # one pooled connection at a time.
            await release_session(session)
            async with create_unit_of_work_with_session() as (search_tool_session, uow):
                search_tools = build_search_tool_service(uow, search_tool_session, config=config)
                # A failed start, as a misconfigured entry fails the config load: on a blank
                # key, a tool whose key is optional searches with no key at all.
                search_tools.refuse_blank_api_keys()
                stored_tools_loaded = await search_tools.load_at_startup()
            # Before the first request, so a stored rule never lets a burst through at boot.
            await load_rate_limit_rules_at_startup(config)
            # After the overrides, not at config load: the web-search URL a searxng tool inherits
            # can be the dashboard-stored one applied just above.
            if missing_backend_url := config.search_tools_without_backend_url():
                logger.warning(
                    "No backend URL for search tool(s): %s. POST /api/v1/search refuses them with a 400 until "
                    "each declares its own 'api_base'.",
                    ", ".join(sorted(missing_backend_url)),
                )
            warn_about_tool_instances(config)
            warn_about_legacy_search_settings(
                config,
                from_file=legacy_search_from_file,
                stored_settings=stored_tool_settings,
                stored_tools_loaded=stored_tools_loaded,
            )
            generated_master_key = None
            if worker_only:
                await adopt_stored_master_key(config, session)
            else:
                generated_master_key = await ensure_master_key(config, session)
                await revoke_sessions_on_master_key_change(config, session)
            settle_configured_providers(config)
            warn_about_ignored_provider_variables(config)
            await load_org_provider_keys_at_startup(session)
            if not worker_only:
                await bootstrap_first_api_key(config, session, app.state.container.resolve(ApiKeyFormatPort, session))
            await release_session(session)
            async with create_unit_of_work() as pricing_uow:
                await initialize_pricing_from_config(config, session, build_deployment_pricing_service(pricing_uow))
            async with create_unit_of_work() as vector_store_uow:
                await adopt_operator_database_name(vector_store_uow, config)
            # Only with the stored tools applied, since the writer reads the
            # merged instance maps, where a stored instance hides the config
            # entry of its name and kind, price included.
            if stored_tools_loaded:
                await initialize_tool_prices_from_config(config, session)
            else:
                logger.warning(
                    "The stored search and fetch tools did not load, so this start writes no config.yml tool "
                    "prices; the next start that loads them writes them."
                )
            await warn_if_require_pricing_without_pricing(config, session, advisory_level)
            await warn_about_unpriced_web_tools(config, session)
            await warn_about_legacy_tool_prices(config, session)
            await warn_if_gateway_tools_lack_pricing(config, session)
            await load_aliases_at_startup(session)
            await load_policies_at_startup(session)
        # After the session above and not inside it: the runner reads through a repository that
        # reaches the database only through a Unit of Work of its own.
        await RoutingService.warn_about_public_endpoints_declared_private(config)
        await load_guardrail_runner_at_startup(
            own_credentials_required=config.organization_guardrails_need_own_credentials
        )
        await load_provider_endpoints_at_startup()
        await load_served_models_at_startup()
        await load_workspace_hosted_access_at_startup()
        await AttachedMcpServerIndex.load_at_startup()
        await load_stored_country_database_at_startup(config)
        if config.effective_sandbox_provider() in SANDBOX_KEY_ENV:
            await load_sandbox_credentials_at_startup(config.effective_sandbox_provider())
        await _move_deployment_providers(config)
        await _import_configured_providers(config)
        await _serve_models_defaults_price(config)
        await load_hosted_names_at_startup(config)
        await load_agent_recommenders_at_startup()
        await _report_hosted_providers_config(config)
        await _warn_about_legacy_tool_grants(config)
        container: Container = app.state.container
        log_writer = create_log_writer(config.log_writer_strategy, container.resolve(UsageSignalPort, None))
        memory_provider_usage = MemoryProviderUsageWriter(enforce=config.budget_strategy.strip().lower() != "disabled")
        app.state.file_store = _resolve_file_store(config, container)
        app.state.trace_content = _resolve_trace_content(config, container)
        app.state.provider_files = container.resolve(ProviderFilePort, None)
        await _warn_about_unreclaimed_files(config, app.state.file_store, app.state.provider_files)
        workers = _start_lifespan_workers(config, container, app, in_app=False)
        feature_workers = [
            (
                asyncio.create_task(_run_feature_worker(feature.name, feature.worker, config)),
                f"{feature.name} worker",
            )
            for feature in app.state.enabled_features
            if feature.worker is not None
        ]

        # Start the writer inside the try so a failure here still runs the cleanup
        # below; the refresher tasks are already created and would otherwise leak.
        log_writer_started = False
        trace_writer: TraceWriter | None = None
        trace_writer_started = False
        content_check: asyncio.Task[None] | None = None
        heap: asyncio.Task[None] | None = None
        app_workers: list[tuple[asyncio.Task[None], _LifespanWorker]] = []
        mcp_serving = AsyncExitStack()
        try:
            mcp_endpoint: McpEndpoint | None = getattr(app.state, "mcp_endpoint", None)
            if mcp_endpoint is not None:
                await mcp_serving.enter_async_context(mcp_endpoint.serving())
            # First inside the try, after every step that can refuse to start, so a refused start
            # never leaves one open.
            app.state.web_provider_client = build_web_provider_client()
            app.state.mcp_tool_listings = McpToolListings()
            if config.trace_capture_enabled and config.trace_content_enabled:
                content_check = asyncio.create_task(_check_trace_content(app.state.trace_content))
            request_traces: RequestTraces | None = getattr(app.state, "request_traces", None)
            if request_traces is not None:
                log_writer = TracingLogWriter(log_writer, request_traces)
                trace_writer = _build_trace_writer(config, app.state.trace_content)
            await log_writer.start()
            log_writer_started = True
            app.state.log_writer = log_writer
            await memory_provider_usage.start()
            app.state.memory_provider_usage = memory_provider_usage
            if trace_writer is not None:
                await trace_writer.start()
                trace_writer_started = True
                app.state.trace_writer = trace_writer
            app.state.serves_api = not worker_only
            # After the writers, which a worker acting as a request to the app records its calls through.
            app_workers = _start_lifespan_workers(config, container, app, in_app=True)
            app.state.app_worker_tasks = [task for task, _worker in app_workers]
            for task in app.state.app_worker_tasks:
                task.add_done_callback(ingestion_ended)
            if worker_only:
                logger.info(
                    "Otari %s worker is ingesting up to %d file(s) at once",
                    __version__,
                    config.vector_store_ingestion_concurrency,
                )
            else:
                # Last, so the setup link is the final thing a first start prints. The
                # link is a credential: shown whatever the log level, here and nowhere else.
                log_plain(
                    *startup_notice(config, __version__, generated_master_key),
                    level=logging.INFO if generated_master_key is None else logging.CRITICAL,
                )
            heap = asyncio.create_task(keep_heap_settled())
            yield
        finally:
            if heap is not None:
                await _stop_refreshers([(heap, "heap")])
            for task in app.state.app_worker_tasks:
                task.remove_done_callback(ingestion_ended)
            # Started last, so stopped first, while the writers they record through still run.
            await _stop_refreshers([(task, f"{worker.name} refresher") for task, worker in app_workers])
            if any(_stopped_badly(task) for task, _worker in app_workers) and app.state.on_ingestion_ended is not None:
                app.state.on_ingestion_ended()
            await mcp_serving.aclose()
            await _stop_refreshers([(task, f"{worker.name} refresher") for task, worker in workers] + feature_workers)
            for _task, worker in [*workers, *app_workers]:
                _reset_worker_cache(worker)
            if log_writer_started:
                await log_writer.stop()
            # Taken off first, so a call that ends while it drains is not queued behind its last batch.
            if getattr(app.state, "memory_provider_usage", None) is memory_provider_usage:
                app.state.memory_provider_usage = None
                await memory_provider_usage.stop()
            # After the log writer, whose last rows may still add LLM spans.
            if trace_writer is not None and trace_writer_started:
                app.state.trace_writer = None
                await trace_writer.stop()
            # After the writer's last batch, which may still seal with them.
            if content_check is not None:
                content_check.cancel()
            trace_content: SpanContent | None = getattr(app.state, "trace_content", None)
            if trace_content is not None:
                trace_content.close()
            # Removed before it closes, so a route served after shutdown fails plainly
            # rather than on a closed client.
            web_provider_client = getattr(app.state, "web_provider_client", None)
            if web_provider_client is not None:
                del app.state.web_provider_client
                await web_provider_client.aclose()
            await close_decision_client()
            await close_database_clients()
            rate_limit_store: RateLimitStorePort | None = getattr(app.state, "rate_limit_store", None)
            if rate_limit_store is not None:
                await rate_limit_store.aclose()
            # After the log writer, whose final flush is the last thing to need
            # a session.
            await dispose_db()
            forget_local_secret_key()

    return lifespan


async def _http_exception_handler(request: Request, exc: Exception) -> Response:
    """A body field survives where a header does not (proxy-dropped); a ``RefusalException`` adds
    its fields beside ``code``.
    """
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    code = error_code_of(exc.headers)
    if isinstance(exc, BodyHTTPException):
        body = exc.body if code is None else {**exc.body, "code": code, **body_fields_of(exc)}
        return with_request_id(request, JSONResponse(body, status_code=exc.status_code, headers=exc.headers))
    if is_openai_error_route(request):
        fields = body_fields_of(exc)
        body = {"detail": exc.detail, **({} if code is None else {"code": code}), **fields}
        body["error"] = openai_error(exc.status_code, exc.detail, code, fields)
        return with_request_id(request, JSONResponse(body, status_code=exc.status_code, headers=exc.headers))
    if code is None:
        return with_request_id(request, await http_exception_handler(request, exc))
    return with_request_id(
        request,
        JSONResponse(
            {"detail": exc.detail, "code": code, **body_fields_of(exc)},
            status_code=exc.status_code,
            headers=exc.headers,
        ),
    )


async def _tenancy_error_handler(request: Request, exc: Exception) -> Response:
    """A 4xx message is rendered as is; a 5xx one describes the deployment, so it is logged and the
    response is generic.
    """
    if not isinstance(exc, TenancyError):  # pragma: no cover - registered for TenancyError only
        raise exc
    if isinstance(exc, DirectToolCallError):
        code = error_code_of(exc.headers)
        body = {"detail": exc.message} if code is None else {"detail": exc.message, "code": code, **body_fields_of(exc)}
        return with_request_id(request, JSONResponse(body, status_code=exc.status_code, headers=exc.headers))
    if isinstance(exc, VectorDatabaseUnavailableError):
        # Written for the caller: it names the kind of failure and that nothing changed, never the database's text.
        return with_request_id(request, JSONResponse({"detail": exc.message}, status_code=exc.status_code))
    if exc.status_code >= status.HTTP_500_INTERNAL_SERVER_ERROR:
        logger.error("Tenancy request failed: %s", exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": "Internal server error"},
        )
    if exc.error_code is None:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message, "code": exc.error_code},
        headers={**error_headers(exc.error_code), **getattr(exc, "challenge", {})},
    )


async def _validation_error_handler(_: Request, exc: Exception) -> Response:
    """FastAPI's default handler echoes the rejected value, leaking a password or master key, so
    ``input`` and ``ctx`` are dropped.
    """
    if not isinstance(exc, RequestValidationError):  # pragma: no cover - registered for it only
        raise exc
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "detail": [
                {"type": error.get("type", ""), "loc": list(error.get("loc", ())), "msg": error.get("msg", "")}
                for error in exc.errors()
            ],
            "code": INVALID_REQUEST,
        },
        headers=error_headers(INVALID_REQUEST),
    )


def create_app(config: GatewayConfig, *, worker_only: bool = False) -> FastAPI:
    """With ``worker_only``, the same process, overlay included, serving nothing but its probes and metrics."""
    _validate_metrics_support(config)
    _validate_client_country_database(config)
    _validate_rate_limit_store(config)
    _validate_memory_service(config)
    config.validate_declared_access()
    refuse_unusable_declared_secrets(config.api_keys, config.master_key)
    validate_secret_key()
    set_config(config)
    # The search and fetch libraries leave their log filters to the host, so a
    # provider URL carrying a query or a key never reaches httpx's own logging.
    # Before any route can make a provider call.
    any_search.install_log_filter()
    any_fetch.install_log_filter()
    register_builtin_fetcher()

    serves_docs = config.enable_docs and not worker_only
    app = _GatewayApp(
        title="otari",
        description="Otari, an OpenAI-compatible AI gateway with API key management",
        version=__version__,
        docs_url=f"{API_ROOT}/docs" if serves_docs else None,
        redoc_url=f"{API_ROOT}/redoc" if serves_docs else None,
        openapi_url=f"{API_ROOT}/openapi.json" if serves_docs else None,
        swagger_ui_oauth2_redirect_url=f"{API_ROOT}/docs/oauth2-redirect",
        generate_unique_id_function=_operation_id,
        lifespan=_create_lifespan(worker_only=worker_only),
    )

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema

        from fastapi.openapi.utils import get_openapi

        openapi_schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
        )

        if "components" not in openapi_schema:
            openapi_schema["components"] = {}
        if "securitySchemes" not in openapi_schema["components"]:
            openapi_schema["components"]["securitySchemes"] = {}

        openapi_schema["components"]["securitySchemes"]["ApiKeyAuth"] = {
            "type": "apiKey",
            "in": "header",
            "name": API_KEY_HEADER,
            "description": f"Enter your API key here (sent as {API_KEY_HEADER} header).",
        }
        openapi_schema["components"]["securitySchemes"]["XApiKeyAuth"] = {
            "type": "apiKey",
            "in": "header",
            "name": X_API_KEY_HEADER,
            "description": "Anthropic-native clients send credentials here (no Bearer prefix).",
        }
        validation_error = openapi_schema["components"].get("schemas", {}).get("HTTPValidationError")
        if validation_error is not None:
            validation_error["properties"]["code"] = {
                "type": "string",
                "const": INVALID_REQUEST,
                "title": "Code",
                "description": "Stable error code, also sent as the Otari-Error-Code header.",
            }

        for path, path_item in openapi_schema.get("paths", {}).items():
            if path in _UNAUTHENTICATED_PATHS or _under(path, _PUBLIC_PREFIXES + _COOKIE_AUTH_PREFIXES):
                continue
            requirement: list[dict[str, list[str]]] = [{"ApiKeyAuth": []}, {"XApiKeyAuth": []}]
            for method, operation in path_item.items():
                if isinstance(operation, dict):
                    operation["security"] = [] if (method, path) in _UNAUTHENTICATED_OPERATIONS else requirement

        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = custom_openapi  # type: ignore[method-assign]

    app.state.app_worker_tasks = []
    app.state.on_ingestion_ended = None
    app.state.mcp_endpoint = None
    if not worker_only:
        _mount_pages(app, config)

    # Middleware stack is registered in reverse order (last-added runs first)
    app.add_middleware(ChangeActorMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    if config.accept_incoming_trace_context:
        app.add_middleware(TraceContextPropagationMiddleware)

    if config.cors_allow_origins or config.cors_inference_origins:
        app.add_middleware(
            ScopedCORSMiddleware,
            allow_origins=config.cors_allow_origins,
            inference_origins=config.cors_inference_origins,
        )

    # Tracks what the gateway is serving right now, so the activity log can show
    # requests in progress and not only settled ones. Unconditional: the entry is
    # a dict insert and delete per request, and the middleware is what guarantees
    # an entry never outlives its response (see gateway.inflight).
    # Asked once, so the routers, the workers, the middleware and the published surfaces cannot
    # disagree when a setting changes after this point.
    app.state.enabled_features = tuple(feature for feature in features.CORE_FEATURES if feature.enabled(config))
    app.state.inflight = InFlightRegistry()
    app.add_middleware(InFlightMiddleware, registry=app.state.inflight)
    app.state.request_traces = None
    app.state.trace_writer = None
    if _records_traces(app.state.enabled_features):
        app.state.request_traces = RequestTraces()
        app.add_middleware(TraceCaptureMiddleware, traces=app.state.request_traces)
    app.add_middleware(RateLimitGrantMiddleware)

    if config.enable_metrics:
        from gateway.metrics import MetricsMiddleware

        app.add_middleware(MetricsMiddleware)

    # Three budgets of the same size: failed sign-ins, the public auth routes
    # (signup, resend, reset request, OAuth, invitation links), and failed
    # verifications, so spending one does not lock a person out of another.
    if config.dashboard_login_rate_limit_per_minute is not None:
        app.state.login_rate_limiter = RateLimiter(config.dashboard_login_rate_limit_per_minute)
        app.state.public_auth_rate_limiter = RateLimiter(config.dashboard_login_rate_limit_per_minute)
        app.state.verification_failure_rate_limiter = RateLimiter(config.dashboard_login_rate_limit_per_minute)
    else:
        app.state.login_rate_limiter = None
        app.state.public_auth_rate_limiter = None
        app.state.verification_failure_rate_limiter = None

    app.state.feedback_rate_limiter = new_feedback_rate_limiter() if config.feedback_enabled else None
    app.state.platform_connect_rate_limiter = new_platform_connect_rate_limiter()

    if config.public_catalog_rate_limit_per_minute is not None:
        app.state.public_catalog_rate_limiter = RateLimiter(config.public_catalog_rate_limit_per_minute)
    else:
        app.state.public_catalog_rate_limiter = None

    app.state.config = config
    app.state.unavailable_model_reporter = build_unavailable_model_reporter(config)

    # Built before the routers because a bootstrap may contribute some; one that cannot be loaded
    # raises.
    app.state.container = build_container(
        config.bootstrap,
        config=config,
        membership_listener=get_membership_listener,
        hosted_provider_service=functools.partial(build_hosted_provider_service, config=config),
        memory_service=functools.partial(build_app_memory_service, state=app.state),
        memory_providers=functools.partial(build_app_memory_provider_service, state=app.state),
        memory_provider_types=functools.partial(app_memory_provider_types, app.state),
        # Started by the lifespan; until then, and after it stops, calls are not metered.
        memory_provider_meter=lambda: getattr(app.state, "memory_provider_usage", None),
        signup_invite=functools.partial(build_invitation_link, config=config),
    )
    install_rate_limits(app, config)

    (register_worker_routers if worker_only else register_routers)(app, config)
    app.add_exception_handler(StarletteHTTPException, _http_exception_handler)
    app.add_exception_handler(TenancyError, _tenancy_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)

    return app


def _mount_pages(app: FastAPI, config: GatewayConfig) -> None:
    @app.get("/auth/{provider}/callback", include_in_schema=False)
    async def oauth_callback_landing(provider: str, request: Request) -> RedirectResponse:
        """Bounce a provider's redirect into the dashboard page that finishes it.

        The provider is given a path this process always answers, because the
        dashboard may be served from another origin or path prefix than the
        gateway. This sends the browser to the page ``DeploymentRoot`` renders
        ahead of the auth gate, carrying the query the provider appended.

        It holds no credential and decides nothing: the code in that query
        is spent by ``POST /api/v1/auth/oauth/{provider}/callback``, which the
        page reaches only after checking the state against the value the
        browser stored. 303 rather than 307, so a browser that followed a
        POST here would not repeat it against a page.

        Not gated on the provider being configured, and not on the bundle
        being built. A person is here because a provider sent them, and
        landing on the dashboard's own "that did not work" panel beats a
        bare 404 from a path they never typed.

        The target is built from ``effective_ui_base_url`` rather than as
        a root-absolute path, so a deployment whose dashboard sits under a
        path prefix (``https://example.com/otari``) sends the browser there
        rather than to the origin's root.
        """
        return RedirectResponse(
            url=callback_landing_target(request.app.state.config, provider, request.url.query),
            status_code=status.HTTP_303_SEE_OTHER,
        )

    # At the root rather than under the API, where an MCP client's configuration expects a short URL.
    if config.mcp_server_enabled:
        app.state.mcp_endpoint = mount_mcp_server(app, config)

    @app.get("/welcome", response_class=HTMLResponse, include_in_schema=False)
    async def root_tutorial() -> str:
        return ROOT_TUTORIAL_HTML

    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon() -> Response:
        return Response(
            content=FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    dashboard_dir = get_dashboard_dir()
    if dashboard_dir is not None:
        index_file = dashboard_dir / "index.html"
        app.mount(
            "/assets",
            StaticFiles(directory=dashboard_dir / "assets"),
            name="dashboard-assets",
        )
        pwa_dir = dashboard_dir / "pwa"
        if pwa_dir.is_dir():
            app.mount("/pwa", StaticFiles(directory=pwa_dir), name="dashboard-pwa")
        # Self-hosted so the page makes no third-party request; the SIL OFL texts are served with
        # the faces as the license requires.
        fonts_dir = dashboard_dir / "fonts"
        if fonts_dir.is_dir():
            app.mount("/fonts", StaticFiles(directory=fonts_dir), name="dashboard-fonts")

        @app.get("/", include_in_schema=False)
        async def dashboard_index() -> FileResponse:
            return FileResponse(index_file, media_type="text/html")

        # Public like the page it describes, and read per request so an in-place rebuild is picked
        # up. The security middleware marks it no-store, which the poll depends on.
        @app.get("/dashboard-build.json", include_in_schema=False)
        async def dashboard_build() -> dict[str, str]:
            return {"build": get_dashboard_build_id(dashboard_dir), "version": __version__}

        app.router.default = dashboard_fallback(index_file, app.router.not_found)
    else:
        logger.info(
            'No dashboard bundle found at gateway/%s, so "/" serves the get-started tutorial '
            "(the API is unaffected). Run `make dashboard` to build it; the Docker image builds it for you.",
            DASHBOARD_PACKAGE_PATH,
        )

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        async def root_index() -> str:
            return ROOT_TUTORIAL_HTML
