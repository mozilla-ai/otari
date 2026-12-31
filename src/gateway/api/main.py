from fastapi import APIRouter, Depends, FastAPI

from gateway.api.deps import require_capability
from gateway.api.routes import (
    admin,
    agent_recommenders,
    agent_routing,
    agent_telemetry,
    aliases,
    audio,
    auth_access_tokens,
    auth_account,
    auth_oauth,
    auth_password,
    auth_password_reset,
    auth_profile,
    auth_session,
    auth_signup,
    auth_webauthn,
    batches,
    bootstrap,
    budgets,
    calling_key,
    catalog,
    chat,
    code_execution,
    country_database,
    decisions,
    embeddings,
    end_users,
    fetch,
    files,
    health,
    hook_guardrails,
    hooks,
    hosted_providers,
    identity,
    images,
    invitations,
    keys,
    mail,
    maintenance_mode,
    mcp,
    mcp_connections,
    mcp_server_requests,
    messages,
    metrics,
    model_overrides,
    models,
    moderations,
    org_provider_keys,
    organization_budgets,
    organization_guardrail_definitions,
    organization_guardrails,
    organization_keys,
    organization_pricing,
    organization_provider_filters,
    organization_routing,
    organization_usage,
    organizations,
    otlp,
    overview,
    playground,
    pricing,
    provider_endpoints,
    providers,
    rate_limits,
    receipts,
    rerank,
    responses,
    retired_root,
    routing,
    scoped_budgets,
    search,
    search_tools,
    settings,
    subagent_savings,
    tinfoil,
    tool_settings,
    tools,
    usage,
    users,
    vector_stores,
    videos,
    web_search_keys,
    worker_health,
    workspace_activation,
    workspace_code_execution_policy,
    workspace_hosted_providers,
    workspace_mcp_servers,
    workspace_member_budget_policies,
    workspace_web_search,
    workspaces,
)

# Re-exported for the entrypoint, which starts them as lifespan workers and may not import a route module.
from gateway.api.routes._job_settlement import run_job_settlement_sweeper
from gateway.api.routes._vector_store_ingestion import run_vector_store_ingestion
from gateway.container import Container
from gateway.core.config import API_ROOT, OTLP_ROOT, GatewayConfig
from gateway.core.feature import CoreFeature


def register_routers(app: FastAPI, config: GatewayConfig) -> None:
    api = APIRouter(prefix=API_ROOT)
    _register_core_routers(api, config, app.state.enabled_features)
    _register_contributed_routers(api, app.state.container)
    app.include_router(api)
    # OTLP is a sibling namespace: OTel owns the /v1/{traces,logs,metrics} tail, so an exporter
    # pointed at {origin}/otlp appends it unaided.
    app.include_router(otlp.router, prefix=OTLP_ROOT)
    app.include_router(retired_root.router)
    if config.enable_metrics:
        app.include_router(metrics.router)


def register_worker_routers(app: FastAPI, config: GatewayConfig) -> None:
    """Probes and metrics alone: no API route, an overlay's included."""
    app.include_router(worker_health.router, prefix=API_ROOT)
    if config.enable_metrics:
        app.include_router(metrics.router)


def _register_contributed_routers(api: APIRouter, container: Container) -> None:
    for contribution in container.router_contributions():
        api.include_router(
            contribution.router,
            dependencies=[Depends(require_capability(contribution.capability))],
        )


# Order is load-bearing: where routers share a prefix, the one whose path could sit behind the
# other's catch-all goes first.
_CORE_ROUTERS: tuple[APIRouter, ...] = (
    chat.router,
    health.router,
    bootstrap.router,
    messages.router,
    responses.router,
    mcp.router,
    hooks.router,
    hook_guardrails.router,
    receipts.tasks_router,
    admin.router,
    auth_session.router,
    auth_password.router,
    auth_account.router,
    auth_profile.router,
    auth_signup.router,
    auth_password_reset.router,
    identity.router,
    # Absent rather than refusing where passkeys are off: a ceremony route answering 503 would still
    # say passkeys exist.
    auth_webauthn.router,
    auth_oauth.router,
    auth_access_tokens.router,
    embeddings.router,
    images.router,
    audio.router,
    rerank.router,
    moderations.router,
    tinfoil.router,
    files.router,
    decisions.router,
    agent_routing.router,
    search.router,
    fetch.router,
    code_execution.router,
    code_execution.catalog_router,
    batches.router,
    videos.router,
    # The operator router goes first: its /discoverable and /metadata would otherwise sit behind the
    # catalog router's {model_id:path} catch-all.
    models.operator_router,
    models.catalog_router,
    catalog.router,
    catalog.operator_router,
    model_overrides.router,
    playground.router,
    providers.catalog_router,
    providers.router,
    hosted_providers.router,
    agent_recommenders.router,
    # The same models, by name only, for the policy form's chooser: an
    # organization's owner or admin writes policies and administers nothing.
    agent_recommenders.decision_models_router,
    keys.router,
    end_users.router,
    end_users.budgets_router,
    users.router,
    organizations.router,
    organization_budgets.budgets_router,
    organization_budgets.ceilings_router,
    organization_pricing.router,
    organization_guardrail_definitions.router,
    organization_guardrails.router,
    organization_provider_filters.router,
    organization_usage.router,
    subagent_savings.router,
    receipts.router,
    organization_routing.policies_router,
    organization_routing.aliases_router,
    organization_routing.fallbacks_router,
    organization_keys.router,
    workspaces.router,
    invitations.router,
    workspace_member_budget_policies.router,
    workspace_activation.router,
    workspace_mcp_servers.router,
    workspace_mcp_servers.organization_router,
    mcp_connections.router,
    mcp_connections.session_router,
    mcp_connections.callback_router,
    mcp_server_requests.router,
    workspace_code_execution_policy.router,
    workspace_web_search.router,
    web_search_keys.org_router,
    web_search_keys.workspace_router,
    vector_stores.router,
    vector_stores.connection_router,
    vector_stores.forget_router,
    vector_stores.operator_router,
    org_provider_keys.operator_router,
    org_provider_keys.org_router,
    org_provider_keys.workspace_router,
    model_overrides.org_router,
    workspace_hosted_providers.router,
    workspace_hosted_providers.policy_router,
    workspace_hosted_providers.filters_router,
    budgets.router,
    scoped_budgets.router,
    overview.router,
    aliases.router,
    provider_endpoints.router,
    routing.router,
    # Operator first, so its DELETE /{model_key:path} does not sit behind the catalog catch-all.
    pricing.operator_router,
    pricing.catalog_router,
    usage.operator_router,
    usage.key_router,
    calling_key.router,
    agent_telemetry.router,
    settings.router,
    rate_limits.router,
    mail.router,
    maintenance_mode.router,
    country_database.router,
    tool_settings.operator_router,
    tool_settings.reader_router,
    tool_settings.catalog_router,
    # The catalog first, because its one route is a fixed path and the operator's end in a path
    # parameter.
    search_tools.catalog_router,
    search_tools.router,
    tools.router,
)


def _register_core_routers(api: APIRouter, config: GatewayConfig, enabled_features: tuple[CoreFeature, ...]) -> None:
    for router in _CORE_ROUTERS:
        if router is auth_webauthn.router and not config.passkeys_enabled:
            continue
        api.include_router(router)
    for feature in enabled_features:
        for feature_router in feature.routers(config):
            api.include_router(feature_router)


__all__ = ["register_routers", "register_worker_routers", "run_job_settlement_sweeper", "run_vector_store_ingestion"]
