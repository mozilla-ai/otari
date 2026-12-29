import uuid
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Annotated

from fastapi import BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.api.deps._base import (
    ContainerDep,
    PortSessionDep,
    UnitOfWorkDep,
    get_config,
    get_container,
    get_enabled_features,
    get_log_writer,
    get_unit_of_work,
    reset_config,
    set_config,
)
from gateway.api.deps._caller import (
    CallerOrganization,
    CallerUsageScope,
    CallerWorkspaceQuery,
    CallerWorkspaces,
)
from gateway.api.deps._deployment_access import deployment_administration_access
from gateway.api.deps.api_keys import (
    ApiKeyFormatPortDep,
    ApiKeyServiceDep,
    FederationTokenExchangeDep,
    build_federation_token_exchange,
    get_api_key_service,
    get_federation_token_exchange,
)
from gateway.api.deps.audit import (
    AuditedOrganizationId,
    AuditServiceDep,
    build_audit_service,
    get_audit_service,
    get_audited_organization_id,
    stream_audit_export,
)
from gateway.api.deps.auth import (
    AUTH_FAILURES,
    SERVICE_KEY_REQUIRED_DETAIL,
    CallingKey,
    ServiceKey,
    authentication_unavailable,
    build_personal_access_token_service,
    catalog_reader_operates_deployment,
    catalog_reader_organization,
    cookie_may_authenticate,
    extract_credential_token,
    get_session_identity,
    is_personal_access_token_request,
    is_valid_master_key,
    misdirected_key_detail,
    reading_through_mcp,
    record_auth_failure,
    refuse_access_tokens,
    refuse_ended_session,
    require_deployment_operator,
    verify_api_key,
    verify_api_key_or_master_key,
    verify_api_key_or_master_key_for_upload,
    verify_catalog_reader,
    verify_catalog_reader_or_public,
    verify_master_key,
    verify_service_key,
)
from gateway.api.deps.batches import BatchResultsServiceDep, build_batch_results_service, get_batch_results_service
from gateway.api.deps.budgets import (
    BudgetServiceDep,
    build_budget_service,
    get_budget_service,
)
from gateway.api.deps.catalog import (
    ListingServices,
    SelectorReindexDep,
    detached_key,
    get_selector_reindex,
    listing_services_on,
)
from gateway.api.deps.identity import (
    CurrentIdentity,
    DeploymentAdministrationAccessDep,
    DeploymentUserServiceDep,
    IdentityServiceDep,
    OAuthAppServiceDep,
    OIDCConnectionServiceDep,
    PersonalAccessTokenServiceDep,
    build_identity_people,
    get_current_identity,
    get_deployment_administration_access,
    get_deployment_user_service,
    get_identity_service,
    get_oauth_app_service,
    get_oidc_connection_service,
    get_personal_access_token_service,
    oauth_app_issuer,
    require_deployment_operator_or_absent,
)
from gateway.api.deps.invitations import (
    ActingMemberDep,
    InvitationAcceptanceDep,
    InvitationLinkDep,
    InvitationsDep,
    build_invitation_link,
    get_acting_member,
    get_invitation_acceptance,
    get_invitation_link,
    get_invitations,
)
from gateway.api.deps.memory import (
    MemoryAccessDep,
    MemoryCallerDep,
    MemoryProviderServiceDep,
    MemoryServiceDep,
    app_memory_provider_types,
    build_app_memory_provider_service,
    build_app_memory_service,
    build_memory_provider_service,
    build_memory_service,
    get_memory_access,
    get_memory_caller,
    get_memory_keys,
    get_memory_provider_service,
    get_memory_provider_types,
    get_memory_ranking,
    get_memory_service,
    get_memory_tool_admission,
    get_recall_vectors,
    memory_caller_for,
    memory_keys_for,
    verify_memory_service_token,
)
from gateway.api.deps.organizations import (
    InvitationMailLimitDep,
    MembershipListenerDep,
    MembershipOrganizationServiceDep,
    OrganizationDomainServiceDep,
    OrganizationServiceDep,
    WorkspaceAccessDep,
    WorkspaceActivationServiceDep,
    WorkspaceServiceDep,
    build_invitation_cleanup,
    build_invitation_delivery,
    get_invitation_mail_limit,
    get_membership_listener,
    get_membership_organization_service,
    get_organization_domain_service,
    get_organization_membership_listener,
    get_organization_service,
    get_user_access,
    get_workspace_access,
    get_workspace_activation_service,
    get_workspace_service,
    invitation_policy_of,
)
from gateway.api.deps.ports import (
    AgentModelRecommenderPortDep,
    BillingPortDep,
    CodeExecutionPortDep,
    EntitlementPortDep,
    GrowthSignalPortDep,
    IdentityProviderPortDep,
    ModelProviderPortDep,
    PersonGrowthSignalPortDep,
    SignupAddressPortDep,
    SignupChallengePortDep,
    SignupInvitePortDep,
    TelemetryStoragePortDep,
    account_country_port_on,
    billing_port_on,
    get_agent_model_recommender_port,
    get_api_key_format_port,
    get_billing_port,
    get_code_execution_port,
    get_entitlement_port,
    get_feedback_delivery_port,
    get_growth_signal_port,
    get_identity_provider_port,
    get_model_provider_port,
    get_person_growth_signal_port,
    get_signup_address_port,
    get_signup_challenge_port,
    get_signup_invite_port,
    get_telemetry_storage_port,
    model_provider_port_on,
)
from gateway.api.deps.routing import (
    CallerWorkspaceDep,
    SubagentDecisionServiceDep,
    get_caller_workspace,
    get_subagent_decision_service,
)
from gateway.api.deps.tools import (
    CodeExecutionEnvironmentServiceDep,
    DirectToolAvailabilityDep,
    DirectToolServiceDep,
    McpToolListingsDep,
    McpWorkspaceServersDep,
    OptionalWebProviderClientDep,
    OrganizationMcpServerWorkspacesDep,
    PlaygroundToolOfferDep,
    SearchCatalogCallerDep,
    SearchToolServiceDep,
    SearchToolTesterDep,
    ToolPorts,
    ToolPortsDep,
    WebProviderClientDep,
    WebSearchKeyServiceDep,
    WorkspaceCodeExecutionPoliciesDep,
    WorkspaceCodeExecutionPolicyServiceDep,
    WorkspaceMcpServersDep,
    WorkspaceWebSearchPoliciesDep,
    WorkspaceWebSearchServiceDep,
    build_mcp_server_fold,
    build_search_tool_refresh,
    build_search_tool_service,
    build_workspace_mcp_server_urls,
    get_code_execution_environment_service,
    get_direct_tool_availability,
    get_direct_tool_service,
    get_mcp_tool_listings,
    get_mcp_workspace_servers,
    get_optional_web_provider_client,
    get_organization_mcp_server_workspaces,
    get_playground_tool_offer,
    get_search_catalog_caller,
    get_search_tool_service,
    get_search_tool_tester,
    get_tool_ports,
    get_web_provider_client,
    get_web_search_key_service,
    get_workspace_code_execution_policies,
    get_workspace_code_execution_policy_service,
    get_workspace_mcp_servers,
    get_workspace_search_keys,
    get_workspace_web_search_policies,
    get_workspace_web_search_service,
)
from gateway.api.deps.traces import (
    TRACE_CONTENT_HEADER_INVALID_DETAIL,
    DatabaseSessionOwners,
    NoSessionOwners,
    OrganizationBreakGlass,
    PlatformBreakGlass,
    TraceServiceDep,
    VisibleWorkspaces,
    VisibleWorkspacesDep,
    asks_to_keep_trace_content,
    build_trace_service,
    get_organization_break_glass,
    get_organization_trace_scope,
    get_platform_break_glass,
    get_trace_service,
    get_visible_workspaces,
    is_workspace_member,
    require_signed_in_reader,
    routed_trace_content,
    workspace_keeps_trace_content,
    workspace_members,
    workspaces_keeping_content_for,
)
from gateway.api.deps.usage_and_telemetry import (
    UsageRowBuilderDep,
    UsageServiceDep,
    get_usage_row_builder,
    get_usage_service,
)
from gateway.api.deps.vector_stores import (
    VectorStoreSearchDep,
    VectorStoreServiceDep,
    build_file_search,
    build_vector_store_ingestion,
    created_vector_stores,
    file_removal_listener,
    get_vector_database_opener,
    get_vector_store_search,
    get_vector_store_service,
    kept_database_secrets,
    vector_database_secrets,
)
from gateway.api.deps.videos import VideoJobServiceDep, build_video_job_service, get_video_job_service
from gateway.core.config import API_ROOT, GatewayConfig
from gateway.core.database import get_db
from gateway.core.unit_of_work import UnitOfWork, create_unit_of_work
from gateway.log_config import logger
from gateway.models.tenancy import MANAGEMENT_ROLES
from gateway.models.tenancy import User as TenancyUser
from gateway.ports.code_execution_port import CodeExecutionPort
from gateway.ports.entitlement_port import EntitlementPort
from gateway.ports.file_storage_port import FileStoragePort
from gateway.ports.model_provider_port import HostedModels
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.repositories.catalog import ModelMetadataOverrideRepository
from gateway.repositories.files import FileRepositories
from gateway.repositories.health_checks import (
    HealthCheckRecoveryRepository,
    HealthCheckResultRepository,
    HealthCheckRunRepository,
    HealthCheckSettingsRepository,
)
from gateway.repositories.identity import IdentityRepositories
from gateway.repositories.inference import InferenceRepositories
from gateway.repositories.mcp_catalog import McpCatalogServerRepository, McpCatalogSyncStateRepository
from gateway.repositories.organizations import OrganizationRepositories
from gateway.repositories.overview.overview_repository import OverviewRepository
from gateway.repositories.pricing import ModelPricingRepository, OrganizationModelPricingRepository
from gateway.repositories.providers import (
    HostedProviderModelRepository,
    HostedProviderRegionRepository,
    HostedProviderRepository,
    HostedProviderVendorRepository,
    OrganizationProviderFilterRepository,
    OrgProviderKeyModelRepository,
    PlatformConnectRepository,
    ProviderEndpointRepository,
    WorkspaceHostedAccessRepository,
    WorkspaceProviderFilterRepository,
    WorkspaceProviderPolicyRepository,
)
from gateway.repositories.rate_limits import RateLimitRuleRepository
from gateway.repositories.routing import AgentRecommenderRepository
from gateway.repositories.tenancy import (
    OrganizationGuardrailDefinitionRepository,
    OrganizationMemberRepository,
    OrganizationRepository,
    OrgProviderKeyRepository,
    UserRepository,
    WorkspaceMemberRepository,
    WorkspaceRepository,
)
from gateway.repositories.tools import (
    McpOAuthFlowRepository,
    McpServerAliasRepository,
    McpServerRequestRepository,
    McpSignInLinkUseRepository,
    McpUserConnectionRepository,
    WorkspaceMcpServerLogoRepository,
    WorkspaceMcpServerOverrideRepository,
    WorkspaceMcpServerRepository,
)
from gateway.repositories.update_check import UpdateCheckStateRepository
from gateway.repositories.users_repository import get_active_user
from gateway.services.catalog import ModelMetadataOverrideService
from gateway.services.code_execution import SandboxContainerRegistry
from gateway.services.feedback import FeedbackService
from gateway.services.files import FileBackends, FileService, SandboxFileBridge, StagedFile
from gateway.services.health_checks import HealthCheckService, UnavailableModelListener
from gateway.services.identity import AccountDeletionService
from gateway.services.inference import (
    InferenceService,
    UnavailableModelReporter,
    WorkspaceFunding,
)
from gateway.services.mail import Mailer
from gateway.services.maintenance_mode_service import is_maintenance_mode
from gateway.services.mcp_catalog import McpCatalogService
from gateway.services.model_discovery_service import DiscoveryDial, HostedDiscovery
from gateway.services.organization_pricing_service import OrganizationPricingService
from gateway.services.organizations import AccountRelease
from gateway.services.overview import OverviewService
from gateway.services.pricing import DeploymentPricingService
from gateway.services.pricing_refresh_service import ModelsDevPriceUpdates
from gateway.services.pricing_service import RequestPrices
from gateway.services.providers import (
    HostedCatalogUpdate,
    HostedProviderService,
    HostedServing,
    HostedSources,
    OrgProviderModelService,
    PlatformClient,
    PlatformConnectService,
    ProviderEndpointService,
    ScheduledRun,
    WorkspaceHostedAccessService,
    hosted_models_for,
    refresh_provider_endpoint_cache,
    refresh_workspace_hosted_access_cache,
)
from gateway.services.rate_limits import RateLimitService
from gateway.services.routing import (
    AgentRecommenderService,
    AutomaticRouter,
    RoutingService,
)
from gateway.services.tenancy import OrganizationService, WorkspaceAccess, organization_guardrail_runner
from gateway.services.tenancy.org_provider_key_service import OrgProviderKeyService, refresh_org_provider_cache
from gateway.services.tenancy.organization_guardrail_definition_service import (
    OrganizationGuardrailDefinitionService,
)
from gateway.services.tenancy.organization_guardrail_service import OrganizationGuardrailService
from gateway.services.tenancy.workspace_mcp_server_service import (
    WorkspaceMcpConnectionEligibility,
    WorkspaceMcpServerService,
)
from gateway.services.tenancy.workspace_service import WorkspaceService
from gateway.services.tools import (
    McpConnectionService,
    McpServerLogoService,
    McpServerRequestService,
    McpSignedInServers,
    McpWorkspaceServers,
)
from gateway.services.update_check import UpdateCheckService
from gateway.services.workspace_scope import default_workspace_id, organization_for_workspace_id
from gateway.types.traces import (
    ContentReader,
    ShareAudience,
    TraceScope,
)


def build_file_service(uow: UnitOfWork, backends: FileBackends, config: GatewayConfig) -> FileService:

    async def reject_unscoped_upload() -> uuid.UUID:
        raise RuntimeError("Unscoped uploads are not supported in this context; specify a workspace.")

    return FileService(
        uow, FileRepositories.on(uow), backends, config, reject_unscoped_upload, file_removal_listener(uow, config)
    )


def _file_backends(request: Request) -> FileBackends | None:
    storage: FileStoragePort | None = getattr(request.app.state, "file_store", None)
    provider_files: ProviderFilePort | None = getattr(request.app.state, "provider_files", None)
    if storage is None or provider_files is None:
        return None
    return FileBackends(storage=storage, provider_files=provider_files)


def build_inference_service(uow: UnitOfWork, config: GatewayConfig) -> InferenceService:
    return InferenceService(
        uow,
        InferenceRepositories.on(uow),
        config,
        country_limited_providers=build_hosted_provider_service(uow, config=config).names_limited_to_countries,
    )


def build_sandbox_file_bridge(
    *,
    raw_request: Request,
    config: GatewayConfig,
    uow: UnitOfWork,
    user_id: str | None,
    workspace_id: uuid.UUID | None,
    inputs: list[StagedFile],
) -> SandboxFileBridge | None:
    backends = _file_backends(raw_request)
    if not config.files_api_enabled or backends is None or user_id is None or workspace_id is None:
        return None
    base = (config.public_base_url or str(raw_request.base_url)).rstrip("/")
    return SandboxFileBridge(
        backends=backends,
        config=config,
        files=build_file_service(uow, backends, config),
        user_id=user_id,
        workspace_id=workspace_id,
        inputs=inputs,
        base_url=f"{base}{API_ROOT}/files",
    )


def build_sandbox_container_registry(
    *,
    config: GatewayConfig,
    uow: UnitOfWork,
    user_id: str | None,
    workspace_id: uuid.UUID | None,
    port: CodeExecutionPort | None,
    may_read_stored_files: bool,
) -> SandboxContainerRegistry | None:
    """may_read_stored_files has no default so a caller cannot drop the check; a container keeps
    what earlier runs staged, so re-entering one reads them.
    """
    if user_id is None or workspace_id is None or port is None or config.sandbox_container_idle_ttl_sec <= 0:
        return None
    return SandboxContainerRegistry(
        uow=uow,
        user_id=user_id,
        workspace_id=workspace_id,
        may_read_stored_files=may_read_stored_files,
        provider=port.label,
        idle_ttl_s=config.sandbox_container_idle_ttl_sec,
        max_lifetime_s=config.sandbox_container_max_lifetime_sec,
    )


def build_model_metadata_override_service(uow: UnitOfWork) -> ModelMetadataOverrideService:
    return ModelMetadataOverrideService(uow, overrides=ModelMetadataOverrideRepository(uow))


def get_model_metadata_override_service(uow: UnitOfWorkDep) -> ModelMetadataOverrideService:
    return build_model_metadata_override_service(uow)


ModelMetadataOverrideServiceDep = Annotated[ModelMetadataOverrideService, Depends(get_model_metadata_override_service)]


async def get_maintenance_mode(db: Annotated[AsyncSession, Depends(get_db)]) -> bool:
    return await is_maintenance_mode(db)


MaintenanceModeDep = Annotated[bool, Depends(get_maintenance_mode)]


def get_inference_service(
    uow: UnitOfWorkDep, config: Annotated[GatewayConfig, Depends(get_config)]
) -> InferenceService:
    return build_inference_service(uow, config)


InferenceServiceDep = Annotated[InferenceService, Depends(get_inference_service)]


def get_mcp_signed_in_servers(db: Annotated[AsyncSession, Depends(get_db)]) -> McpSignedInServers:
    return McpSignedInServers(McpUserConnectionRepository(db))


McpSignedInServersDep = Annotated[McpSignedInServers, Depends(get_mcp_signed_in_servers)]


def get_overview_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    membership_listener: MembershipListenerDep,
) -> OverviewService:
    return OverviewService(
        OverviewRepository(db),
        OrganizationService(db, membership_listener=None),
        deployment_administration_access(db),
        WorkspaceService(db, uow=uow, membership_listener=membership_listener),
    )


OverviewServiceDep = Annotated[OverviewService, Depends(get_overview_service)]


def get_organization_guardrail_definition_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> OrganizationGuardrailDefinitionService:
    """The runner is wired here because it imports the service for the secret-split undo, so
    importing it in the service would form a cycle.
    """
    return OrganizationGuardrailDefinitionService(
        definitions=OrganizationGuardrailDefinitionRepository(uow),
        organizations=OrganizationService(db, membership_listener=None),
        uow=uow,
        build_state=organization_guardrail_runner.build_state,
        build_refusal=organization_guardrail_runner.build_refusal,
        rebuild=organization_guardrail_runner.rebuild_definition,
        handle=organization_guardrail_runner.handle,
    )


OrganizationGuardrailDefinitionServiceDep = Annotated[
    OrganizationGuardrailDefinitionService, Depends(get_organization_guardrail_definition_service)
]


def get_workspace_funding(db: PortSessionDep, billing: BillingPortDep) -> WorkspaceFunding:
    return WorkspaceFunding(billing, partial(organization_for_workspace_id, db))


WorkspaceFundingDep = Annotated[WorkspaceFunding, Depends(get_workspace_funding)]


def get_mcp_connection_service(
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> McpConnectionService:
    return McpConnectionService(
        uow,
        WorkspaceMcpServerRepository(uow),
        McpUserConnectionRepository(uow),
        McpOAuthFlowRepository(uow),
        McpSignInLinkUseRepository(uow),
        config,
        eligibility=WorkspaceMcpConnectionEligibility(
            uow,
            WorkspaceRepository(uow),
            WorkspaceMemberRepository(uow),
            OrganizationMemberRepository(uow),
            UserRepository(uow),
        ),
        users=get_user_access(uow),
        views=McpWorkspaceServers(
            WorkspaceMcpServerRepository(uow), WorkspaceMcpServerOverrideRepository(uow), McpServerAliasRepository(uow)
        ),
    )


McpConnectionServiceDep = Annotated[McpConnectionService, Depends(get_mcp_connection_service)]


def get_org_provider_key_service(
    db: Annotated[AsyncSession, Depends(get_db)], config: Annotated[GatewayConfig, Depends(get_config)]
) -> OrgProviderKeyService:
    return OrgProviderKeyService(db, config)


OrgProviderKeyServiceDep = Annotated[OrgProviderKeyService, Depends(get_org_provider_key_service)]


def get_organization_guardrail_service(db: Annotated[AsyncSession, Depends(get_db)]) -> OrganizationGuardrailService:
    return OrganizationGuardrailService(db)


OrganizationGuardrailServiceDep = Annotated[OrganizationGuardrailService, Depends(get_organization_guardrail_service)]


def get_org_provider_model_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    model_provider: ModelProviderPortDep,
) -> OrgProviderModelService:
    return OrgProviderModelService(
        uow,
        config=config,
        organizations=OrganizationService(db, membership_listener=None),
        provider_keys=OrgProviderKeyService(db, config),
        org_pricing=OrganizationPricingService(db, config, model_provider=model_provider),
        models=OrgProviderKeyModelRepository(uow),
        keys=OrgProviderKeyRepository(db),
        metadata_overrides=build_model_metadata_override_service(uow),
        refresh_overlay=lambda: refresh_org_provider_cache(db),
    )


OrgProviderModelServiceDep = Annotated[OrgProviderModelService, Depends(get_org_provider_model_service)]


def get_provider_endpoint_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> ProviderEndpointService:

    async def resolve_workspace(workspace_id: uuid.UUID | None) -> uuid.UUID | None:
        if workspace_id is None:
            return await default_workspace_id(db)
        return workspace_id if await WorkspaceRepository(db).get(workspace_id) is not None else None

    async def user_is_active(user_id: str) -> bool:
        return await get_active_user(db, user_id) is not None

    return ProviderEndpointService(
        uow,
        config=config,
        endpoints=ProviderEndpointRepository(uow),
        resolve_workspace=resolve_workspace,
        user_is_active=user_is_active,
        refresh_cache=lambda: refresh_provider_endpoint_cache(uow),
    )


ProviderEndpointServiceDep = Annotated[ProviderEndpointService, Depends(get_provider_endpoint_service)]


def get_workspace_hosted_access_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    access: WorkspaceAccessDep,
    org_provider_keys: OrgProviderKeyServiceDep,
    model_provider: ModelProviderPortDep,
) -> WorkspaceHostedAccessService:

    async def hosted_models(organization_id: uuid.UUID | None) -> HostedModels:
        return await hosted_models_for(model_provider, organization_id=organization_id)

    async def byo_providers(workspace_id: uuid.UUID) -> frozenset[str]:
        return await org_provider_keys.get_workspace_byo_providers(workspace_id=workspace_id)

    return WorkspaceHostedAccessService(
        uow,
        rules=WorkspaceHostedAccessRepository(uow),
        policies=WorkspaceProviderPolicyRepository(uow),
        filters=OrganizationProviderFilterRepository(uow),
        workspace_filters=WorkspaceProviderFilterRepository(uow),
        access=access,
        hosted_models=hosted_models,
        byo_providers=byo_providers,
        key_names=org_provider_keys.filter_key_names,
        refresh_cache=lambda: refresh_workspace_hosted_access_cache(uow),
    )


WorkspaceHostedAccessServiceDep = Annotated[WorkspaceHostedAccessService, Depends(get_workspace_hosted_access_service)]


def build_deployment_pricing_service(uow: UnitOfWork) -> DeploymentPricingService:
    return DeploymentPricingService(
        uow, pricing=ModelPricingRepository(uow), overrides=OrganizationModelPricingRepository(uow)
    )


def build_hosted_provider_service(uow: UnitOfWork, *, config: GatewayConfig) -> HostedProviderService:
    providers = HostedProviderRepository(uow)
    regions = HostedProviderRegionRepository(uow)
    sources = HostedSources(config, providers, regions)
    models = HostedProviderModelRepository(uow)
    vendors = HostedProviderVendorRepository(uow)

    def serving(*, read_all: bool) -> HostedServing:
        return HostedServing(uow, sources=sources, models=models, vendors=vendors, read_all=read_all)

    return HostedProviderService(
        uow,
        config=config,
        providers=providers,
        regions=regions,
        sources=sources,
        models=models,
        vendors=vendors,
        endpoints=ProviderEndpointRepository(uow),
        pricing=build_deployment_pricing_service(uow),
        live_byo_pairs=OrgProviderKeyRepository(uow).live_provider_pairs,
        organization_exists=OrganizationRepository(uow).exists,
        metadata_overrides=build_model_metadata_override_service(uow),
        serving=serving,
    )


def get_hosted_provider_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> HostedProviderService:
    return build_hosted_provider_service(uow, config=config)


HostedProviderServiceDep = Annotated[HostedProviderService, Depends(get_hosted_provider_service)]


def get_platform_client(config: Annotated[GatewayConfig, Depends(get_config)]) -> PlatformClient:
    return PlatformClient(config.platform_url)


def get_platform_connect_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    hosted: HostedProviderServiceDep,
    client: Annotated[PlatformClient, Depends(get_platform_client)],
) -> PlatformConnectService:
    return PlatformConnectService(uow, attempts=PlatformConnectRepository(uow), hosted=hosted, client=client)


PlatformConnectServiceDep = Annotated[PlatformConnectService, Depends(get_platform_connect_service)]


def get_agent_recommender_service(uow: Annotated[UnitOfWork, Depends(get_unit_of_work)]) -> AgentRecommenderService:
    return AgentRecommenderService(uow, AgentRecommenderRepository(uow))


AgentRecommenderServiceDep = Annotated[AgentRecommenderService, Depends(get_agent_recommender_service)]


def build_hosted_catalog_update(uow: UnitOfWork, *, config: GatewayConfig) -> HostedCatalogUpdate:
    return HostedCatalogUpdate(build_hosted_provider_service(uow, config=config), ModelsDevPriceUpdates(config))


def get_hosted_catalog_update(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> HostedCatalogUpdate:
    return build_hosted_catalog_update(uow, config=config)


HostedCatalogUpdateDep = Annotated[HostedCatalogUpdate, Depends(get_hosted_catalog_update)]


def build_scheduled_catalog_update(config: GatewayConfig) -> ScheduledRun:

    async def run(policy: str, interval_seconds: float) -> str | None:
        async with create_unit_of_work() as uow:
            return await build_hosted_catalog_update(uow, config=config).run_scheduled(policy, interval_seconds)

    return run


def build_hosted_discovery(config: GatewayConfig) -> HostedDiscovery:

    async def dials() -> dict[str, DiscoveryDial]:
        async with create_unit_of_work() as uow:
            return await build_hosted_provider_service(uow, config=config).discovery_dials()

    return dials


def get_rate_limit_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> RateLimitService:
    return RateLimitService(uow, RateLimitRuleRepository(uow), config)


RateLimitServiceDep = Annotated[RateLimitService, Depends(get_rate_limit_service)]


def build_health_check_service(uow: UnitOfWork, config: GatewayConfig) -> HealthCheckService:
    return HealthCheckService(
        uow,
        HealthCheckSettingsRepository(uow),
        HealthCheckRunRepository(uow),
        HealthCheckResultRepository(uow),
        HealthCheckRecoveryRepository(uow),
        build_hosted_provider_service(uow, config=config),
        config,
    )


def get_health_check_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> HealthCheckService:
    return build_health_check_service(uow, config)


HealthCheckServiceDep = Annotated[HealthCheckService, Depends(get_health_check_service)]


def build_mcp_catalog_service(
    uow: UnitOfWork, config: GatewayConfig, workspaces: WorkspaceAccess | None = None
) -> McpCatalogService:
    return McpCatalogService(
        uow,
        McpCatalogServerRepository(uow),
        McpCatalogSyncStateRepository(uow),
        workspaces,
        config,
        workspace_servers=build_workspace_mcp_server_urls(uow),
    )


def get_mcp_catalog_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
    workspaces: WorkspaceAccessDep,
) -> McpCatalogService:
    return build_mcp_catalog_service(uow, config, workspaces)


async def master_key_caller_operates_deployment(
    db: Annotated[AsyncSession, Depends(get_db)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
    _master_key: Annotated[str | None, Depends(verify_master_key)],
) -> bool:
    if session_identity is not None:
        return await deployment_administration_access(db).has_administration_access(session_identity)
    return True


OperatesDeployment = Annotated[bool, Depends(master_key_caller_operates_deployment)]
McpCatalogServiceDep = Annotated[McpCatalogService, Depends(get_mcp_catalog_service)]


def get_mcp_server_logo_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    workspaces: WorkspaceAccessDep,
    catalog: McpCatalogServiceDep,
) -> McpServerLogoService:
    return McpServerLogoService(
        uow, WorkspaceMcpServerRepository(uow), WorkspaceMcpServerLogoRepository(uow), workspaces, catalog
    )


McpServerLogoServiceDep = Annotated[McpServerLogoService, Depends(get_mcp_server_logo_service)]


def get_mcp_server_request_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    workspaces: WorkspaceAccessDep,
    catalog: McpCatalogServiceDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    background_tasks: BackgroundTasks,
) -> McpServerRequestService:
    return McpServerRequestService(
        uow,
        McpServerRequestRepository(uow),
        build_workspace_mcp_server_urls(uow),
        workspaces,
        catalog,
        Mailer(config),
        send_later=background_tasks.add_task,
    )


McpServerRequestServiceDep = Annotated[McpServerRequestService, Depends(get_mcp_server_request_service)]


def get_workspace_mcp_server_service(
    db: Annotated[AsyncSession, Depends(get_db)],
    api_keys: ApiKeyServiceDep,
    connections: McpConnectionServiceDep,
    requests: McpServerRequestServiceDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> WorkspaceMcpServerService:
    return WorkspaceMcpServerService(
        db, api_keys, connections=connections, requests=requests, fold=build_mcp_server_fold(db), config=config
    )


WorkspaceMcpServerServiceDep = Annotated[WorkspaceMcpServerService, Depends(get_workspace_mcp_server_service)]


def build_unavailable_model_reporter(config: GatewayConfig) -> UnavailableModelReporter:
    return UnavailableModelReporter(UnavailableModelListener(lambda uow: build_health_check_service(uow, config)))


def get_unavailable_model_reporter(request: Request) -> UnavailableModelReporter:
    reporter: UnavailableModelReporter = request.app.state.unavailable_model_reporter
    return reporter


def build_update_check_service(uow: UnitOfWork, config: GatewayConfig) -> UpdateCheckService:
    return UpdateCheckService(uow, UpdateCheckStateRepository(uow), config)


def get_update_check_service(
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> UpdateCheckService:
    return build_update_check_service(uow, config)


UpdateCheckServiceDep = Annotated[UpdateCheckService, Depends(get_update_check_service)]


def get_request_prices(db: AsyncSession, organization_id: uuid.UUID | None) -> RequestPrices:
    return RequestPrices(organization_id, OrganizationModelPricingRepository(db))


def get_automatic_router(request: Request) -> AutomaticRouter:
    app_state = getattr(request.scope.get("app"), "state", None)
    router = getattr(app_state, "automatic_router", None)
    if router is None:
        router = AutomaticRouter()
        if app_state is not None:
            app_state.automatic_router = router
    return router


def get_routing_service(
    uow: UnitOfWorkDep,
    config: Annotated[GatewayConfig, Depends(get_config)],
    organizations: OrganizationServiceDep,
) -> RoutingService:
    return RoutingService(
        config, get_usage_service(uow), get_api_key_service(uow), uow=uow, organizations=organizations
    )


RoutingServiceDep = Annotated[RoutingService, Depends(get_routing_service)]


def require_capability(capability: str) -> Callable[[EntitlementPort], Awaitable[None]]:
    """A refusal carries the same 404 as a path nothing serves so the response does not reveal the
    surface exists; the refusal is logged.
    """

    async def _require(entitlements: EntitlementPortDep) -> None:
        if capability not in await entitlements.entitlements():
            logger.warning("Refused a request to a surface gated on capability %r: not entitled", capability)
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")

    return _require


def get_file_store(request: Request) -> FileStoragePort:
    store: FileStoragePort = request.app.state.file_store
    return store


def get_file_service(
    request: Request,
    uow: Annotated[UnitOfWork, Depends(get_unit_of_work)],
    db: Annotated[AsyncSession, Depends(get_db)],
    config: Annotated[GatewayConfig, Depends(get_config)],
) -> FileService:
    backends = _file_backends(request)
    if backends is None:
        raise RuntimeError("Files are served only where this build binds a file store")
    return FileService(
        uow,
        FileRepositories.on(uow),
        backends,
        config,
        lambda: default_workspace_id(db),
        file_removal_listener(uow, config),
    )


FileServiceDep = Annotated[FileService, Depends(get_file_service)]


async def get_optional_file_service(
    request: Request,
    config: Annotated[GatewayConfig, Depends(get_config)],
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
) -> FileService | None:
    backends = _file_backends(request)
    if backends is None:
        return None
    return FileService(
        uow,
        FileRepositories.on(uow),
        backends,
        config,
        lambda: default_workspace_id(db),
        file_removal_listener(uow, config),
    )


OptionalFileServiceDep = Annotated[FileService | None, Depends(get_optional_file_service)]


async def get_account_deletion_service(
    request: Request,
    db: Annotated[AsyncSession, Depends(get_db)],
    uow: UnitOfWorkDep,
    files: OptionalFileServiceDep,
    traces: TraceServiceDep,
    telemetry: TelemetryStoragePortDep,
    provider_keys: OrgProviderKeyServiceDep,
    endpoints: ProviderEndpointServiceDep,
    web_search_keys: WebSearchKeyServiceDep,
    mcp_servers: WorkspaceMcpServerServiceDep,
    guardrails: OrganizationGuardrailDefinitionServiceDep,
) -> AccountDeletionService:
    identities = IdentityRepositories.on(uow)
    return AccountDeletionService(
        uow,
        identities,
        bootstrap_operator_id=await OrganizationService(db, membership_listener=None).bootstrap_operator_id(),
        organizations=AccountRelease(OrganizationRepositories.on(uow), get_membership_listener(uow)),
        users=get_user_access(uow),
        keys=get_api_key_service(uow),
        usage=get_usage_service(uow),
        files=files,
        traces=traces,
        trace_writer=getattr(request.app.state, "trace_writer", None),
        telemetry=telemetry,
        secrets=(
            provider_keys,
            endpoints,
            web_search_keys,
            mcp_servers,
            guardrails,
            identities.connections,
            vector_database_secrets(uow),
            kept_database_secrets(uow),
        ),
        created=created_vector_stores(uow),
    )


AccountDeletionServiceDep = Annotated[AccountDeletionService, Depends(get_account_deletion_service)]


async def get_deployment_trace_scope(
    workspace_ids: CallerWorkspaces,
    organization_id: CallerOrganization,
    identity: CurrentIdentity,
    db: Annotated[AsyncSession, Depends(get_db)],
    session_identity: Annotated[TenancyUser | None, Depends(get_session_identity)],
) -> TraceScope:
    if session_identity is None:
        return TraceScope.workspaces(workspace_ids)
    audiences: set[ShareAudience] = {"deployment_operator"}
    membership = await OrganizationMemberRepository(db).get_active_by_organization_and_user(
        organization_id, identity.id
    )
    if membership is not None and membership.role in MANAGEMENT_ROLES:
        audiences.add("organization_admins")
    return TraceScope.workspaces(
        workspace_ids,
        reader=ContentReader(
            user_id=identity.id, email=identity.email or str(identity.id), audiences=frozenset(audiences)
        ),
    )


def get_feedback_service() -> FeedbackService:
    return FeedbackService()


__all__ = [
    "VectorStoreSearchDep",
    "VectorStoreServiceDep",
    "VideoJobServiceDep",
    "AUTH_FAILURES",
    "AccountDeletionServiceDep",
    "ActingMemberDep",
    "AgentModelRecommenderPortDep",
    "AgentRecommenderServiceDep",
    "ApiKeyFormatPortDep",
    "ApiKeyServiceDep",
    "BatchResultsServiceDep",
    "BillingPortDep",
    "BudgetServiceDep",
    "CallerOrganization",
    "CallerUsageScope",
    "CallerWorkspaceDep",
    "CallerWorkspaceQuery",
    "CallerWorkspaces",
    "CallingKey",
    "CodeExecutionEnvironmentServiceDep",
    "CodeExecutionPortDep",
    "ContainerDep",
    "CurrentIdentity",
    "DatabaseSessionOwners",
    "DeploymentAdministrationAccessDep",
    "DeploymentUserServiceDep",
    "DirectToolAvailabilityDep",
    "DirectToolServiceDep",
    "EntitlementPortDep",
    "FederationTokenExchangeDep",
    "FileServiceDep",
    "GrowthSignalPortDep",
    "HealthCheckServiceDep",
    "HostedProviderServiceDep",
    "IdentityProviderPortDep",
    "IdentityServiceDep",
    "InferenceServiceDep",
    "InvitationAcceptanceDep",
    "InvitationLinkDep",
    "InvitationMailLimitDep",
    "InvitationsDep",
    "ListingServices",
    "MaintenanceModeDep",
    "McpCatalogServiceDep",
    "McpServerRequestServiceDep",
    "MembershipListenerDep",
    "MembershipOrganizationServiceDep",
    "ModelMetadataOverrideServiceDep",
    "ModelProviderPortDep",
    "NoSessionOwners",
    "OAuthAppServiceDep",
    "PersonalAccessTokenServiceDep",
    "OIDCConnectionServiceDep",
    "OperatesDeployment",
    "OptionalFileServiceDep",
    "McpToolListingsDep",
    "OptionalWebProviderClientDep",
    "OrgProviderModelServiceDep",
    "OrganizationBreakGlass",
    "OrganizationDomainServiceDep",
    "OrganizationServiceDep",
    "OverviewServiceDep",
    "PersonGrowthSignalPortDep",
    "PlatformBreakGlass",
    "PlatformConnectServiceDep",
    "PlaygroundToolOfferDep",
    "PortSessionDep",
    "RateLimitServiceDep",
    "RoutingServiceDep",
    "SERVICE_KEY_REQUIRED_DETAIL",
    "SearchCatalogCallerDep",
    "SearchToolServiceDep",
    "SearchToolTesterDep",
    "SelectorReindexDep",
    "ServiceKey",
    "SignupAddressPortDep",
    "SignupChallengePortDep",
    "SignupInvitePortDep",
    "SubagentDecisionServiceDep",
    "TRACE_CONTENT_HEADER_INVALID_DETAIL",
    "TelemetryStoragePortDep",
    "ToolPorts",
    "ToolPortsDep",
    "TraceServiceDep",
    "UnitOfWorkDep",
    "UpdateCheckServiceDep",
    "UsageRowBuilderDep",
    "UsageServiceDep",
    "VisibleWorkspaces",
    "VisibleWorkspacesDep",
    "WebProviderClientDep",
    "WebSearchKeyServiceDep",
    "OrganizationMcpServerWorkspacesDep",
    "McpWorkspaceServersDep",
    "get_mcp_workspace_servers",
    "WorkspaceAccessDep",
    "WorkspaceActivationServiceDep",
    "WorkspaceCodeExecutionPoliciesDep",
    "WorkspaceCodeExecutionPolicyServiceDep",
    "WorkspaceMcpServerServiceDep",
    "WorkspaceMcpServersDep",
    "WorkspaceServiceDep",
    "WorkspaceWebSearchPoliciesDep",
    "WorkspaceWebSearchServiceDep",
    "account_country_port_on",
    "asks_to_keep_trace_content",
    "billing_port_on",
    "build_audit_service",
    "build_budget_service",
    "build_federation_token_exchange",
    "build_health_check_service",
    "build_identity_people",
    "build_invitation_cleanup",
    "build_invitation_delivery",
    "build_invitation_link",
    "build_mcp_catalog_service",
    "build_personal_access_token_service",
    "build_search_tool_refresh",
    "build_search_tool_service",
    "build_batch_results_service",
    "build_trace_service",
    "build_video_job_service",
    "build_unavailable_model_reporter",
    "build_update_check_service",
    "build_mcp_server_fold",
    "build_workspace_mcp_server_urls",
    "catalog_reader_operates_deployment",
    "catalog_reader_organization",
    "authentication_unavailable",
    "cookie_may_authenticate",
    "extract_credential_token",
    "get_acting_member",
    "get_agent_model_recommender_port",
    "get_api_key_format_port",
    "get_api_key_service",
    "AuditServiceDep",
    "AuditedOrganizationId",
    "get_audit_service",
    "get_audited_organization_id",
    "get_billing_port",
    "get_budget_service",
    "get_caller_workspace",
    "get_code_execution_environment_service",
    "get_code_execution_port",
    "get_config",
    "get_container",
    "get_current_identity",
    "get_db",
    "get_deployment_administration_access",
    "get_deployment_user_service",
    "get_direct_tool_availability",
    "get_direct_tool_service",
    "get_enabled_features",
    "get_entitlement_port",
    "get_federation_token_exchange",
    "get_feedback_delivery_port",
    "get_feedback_service",
    "get_file_store",
    "get_growth_signal_port",
    "get_identity_provider_port",
    "get_identity_service",
    "get_invitation_acceptance",
    "get_invitation_link",
    "get_invitation_mail_limit",
    "get_invitations",
    "get_log_writer",
    "get_membership_listener",
    "get_organization_membership_listener",
    "get_membership_organization_service",
    "get_model_provider_port",
    "get_oauth_app_service",
    "get_oidc_connection_service",
    "get_optional_web_provider_client",
    "get_organization_break_glass",
    "get_organization_domain_service",
    "get_organization_service",
    "get_organization_trace_scope",
    "get_personal_access_token_service",
    "get_person_growth_signal_port",
    "get_platform_break_glass",
    "get_platform_client",
    "get_playground_tool_offer",
    "get_search_catalog_caller",
    "get_search_tool_service",
    "get_search_tool_tester",
    "detached_key",
    "get_selector_reindex",
    "get_session_identity",
    "get_signup_address_port",
    "get_signup_challenge_port",
    "get_signup_invite_port",
    "get_subagent_decision_service",
    "get_telemetry_storage_port",
    "get_tool_ports",
    "get_trace_service",
    "get_unavailable_model_reporter",
    "get_unit_of_work",
    "get_batch_results_service",
    "get_usage_row_builder",
    "get_vector_database_opener",
    "build_vector_store_ingestion",
    "build_file_search",
    "get_vector_store_search",
    "get_vector_store_service",
    "get_video_job_service",
    "get_user_access",
    "get_visible_workspaces",
    "get_mcp_tool_listings",
    "get_web_provider_client",
    "get_web_search_key_service",
    "get_organization_mcp_server_workspaces",
    "get_workspace_access",
    "get_workspace_activation_service",
    "get_workspace_code_execution_policies",
    "get_workspace_code_execution_policy_service",
    "get_workspace_mcp_server_service",
    "get_workspace_mcp_servers",
    "get_workspace_search_keys",
    "get_workspace_service",
    "invitation_policy_of",
    "get_workspace_web_search_policies",
    "get_workspace_web_search_service",
    "is_personal_access_token_request",
    "is_valid_master_key",
    "is_workspace_member",
    "listing_services_on",
    "misdirected_key_detail",
    "model_provider_port_on",
    "oauth_app_issuer",
    "reading_through_mcp",
    "record_auth_failure",
    "refuse_access_tokens",
    "refuse_ended_session",
    "require_capability",
    "require_deployment_operator",
    "require_deployment_operator_or_absent",
    "require_signed_in_reader",
    "reset_config",
    "routed_trace_content",
    "set_config",
    "stream_audit_export",
    "verify_api_key",
    "verify_api_key_or_master_key",
    "verify_api_key_or_master_key_for_upload",
    "verify_catalog_reader",
    "verify_catalog_reader_or_public",
    "verify_master_key",
    "verify_service_key",
    "workspace_keeps_trace_content",
    "workspace_members",
    "workspaces_keeping_content_for",
    "verify_memory_service_token",
    "memory_keys_for",
    "build_app_memory_service",
    "build_memory_service",
    "MemoryAccessDep",
    "app_memory_provider_types",
    "build_app_memory_provider_service",
    "build_memory_provider_service",
    "get_memory_provider_service",
    "get_memory_provider_types",
    "MemoryProviderServiceDep",
    "MemoryServiceDep",
    "MemoryCallerDep",
    "get_memory_caller",
    "get_memory_keys",
    "get_memory_ranking",
    "get_memory_access",
    "get_memory_service",
    "get_memory_tool_admission",
    "get_recall_vectors",
    "memory_caller_for",
]
