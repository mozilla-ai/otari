// Builders for the API shapes a test needs whole.
//
// These live here because the shapes now come from the generated client, so a
// field the gateway adds arrives in every test at once. Written out inline, that
// meant six files failing to compile over a field none of them cared about. A
// builder fills the whole shape with neutral values and takes an override for
// the part under test, so a test states what it is about and nothing else.

import type {
  ActivationAttempt,
  ApiKey,
  Budget,
  CallerOrganizationMembership,
  CatalogModelSummary,
  CatalogResponse,
  DeploymentBootstrap,
  DeploymentUser,
  McpCatalogServer,
  McpCatalogSyncStatus,
  McpServerFoldCandidate,
  OidcConnection,
  OidcConnectionDomain,
  Organization,
  OrganizationContext,
  OrganizationDomain,
  OrganizationGuardrail,
  OrganizationGuardrailDefinition,
  OrganizationMember,
  OrganizationPricingOverride,
  OrganizationSpendCeiling,
  OrganizationSso,
  OrganizationSsoEnforcement,
  OrganizationSsoPreflight,
  OrganizationSsoPreflightMember,
  OrgProviderKey,
  OrgProviderModel,
  OwnSpendCeiling,
  PendingOrganizationInvitation,
  PricingResponse,
  Receipt,
  ReceiptDetail,
  ReceiptSession,
  SavingsAmounts,
  ScopedBudget,
  SubagentSavings,
  SubagentSavingsTotals,
  TaskBudget,
  UpdateCheckStatus,
  UsageTotals,
  User,
  Workspace,
  WorkspaceActivation,
  WorkspaceBudgetDefault,
  WorkspaceCodeExecutionPolicy,
  WorkspaceHostedProvider,
  WorkspaceMcpServer,
  WorkspaceMcpServerGrant,
  WorkspaceMcpServerHealth,
  WorkspaceMember,
  WorkspaceProviderKeyOverride,
  WorkspaceWebSearchConfig,
} from "@/client"

export function catalogModelSummary(
  overrides: Partial<CatalogModelSummary> &
    Pick<CatalogModelSummary, "id" | "selectors">,
): CatalogModelSummary {
  return {
    name: overrides.id,
    // The indexed catalog is the ordinary state, so it is the default; a test
    // opts into the unindexed one by passing `selector: null` explicitly.
    selector: overrides.id,
    vendor: null,
    capabilities: {
      reasoning: false,
      tool_call: false,
      structured_output: false,
      attachment: false,
      temperature: false,
    },
    input_modalities: [],
    output_modalities: [],
    deprecated: false,
    open_weights: false,
    offering_count: overrides.selectors.length,
    provider_count: overrides.selectors.length,
    providers: [],
    price_sources: [],
    unpriced_count: overrides.selectors.length,
    discovered: true,
    ...overrides,
  }
}

export function catalogResponse(
  models: CatalogModelSummary[],
  overrides: Partial<Omit<CatalogResponse, "models">> = {},
): CatalogResponse {
  return {
    default_pricing: false,
    defaults_as_of: null,
    metadata_available: false,
    // The route's own answer: the matches before the window, which with no
    // window is however many the fixture carries.
    count: models.length,
    models,
    ...overrides,
  }
}

export function usageTotals(overrides: Partial<UsageTotals> = {}): UsageTotals {
  return {
    cost: 0,
    prompt_tokens: 0,
    completion_tokens: 0,
    total_tokens: 0,
    cache_read_tokens: 0,
    cache_write_tokens: 0,
    cache_write_1h_tokens: 0,
    reasoning_tokens: 0,
    billed_input_tokens: 0,
    billed_output_tokens: 0,
    deployment_paid_cost: 0,
    request_count: 0,
    error_count: 0,
    unpriced_requests: 0,
    avg_latency_ms: null,
    ...overrides,
  }
}

export function pricingResponse(
  overrides: Partial<PricingResponse> & Pick<PricingResponse, "model_key">,
): PricingResponse {
  return {
    kind: "model",
    effective_at: "2026-01-01T00:00:00Z",
    input_price_per_million: 0,
    output_price_per_million: 0,
    cache_read_price_per_million: null,
    cache_write_price_per_million: null,
    pricing_tiers: [],
    unit: "token",
    rates: {},
    origin: "api",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  }
}

// The surface names a gateway hosts, kept in step with SURFACES in
// src/gateway/api/routes/bootstrap.py. A test that wants a surface hidden
// overrides `surfaces` rather than editing this.
export const SURFACES = [
  "admin",
  "agent_recommenders",
  "budgets",
  "health_checks",
  "hosted_providers",
  "keys",
  "mcp_catalog",
  "models",
  "organization_guardrails",
  "organization_providers",
  "organization_sso",
  "organization_usage",
  "organizations",
  "playground",
  "pricing",
  "routing",
  "settings",
  "subagent_savings",
  "tools",
  "update_check",
  "usage",
  "users",
  "workspaces",
]

/** The deployment bootstrap. See useDeployment. */
export function bootstrap(
  overrides: Partial<DeploymentBootstrap> = {},
): DeploymentBootstrap {
  return {
    surfaces: [...SURFACES],
    // The master key, because an unclaimed deployment is what a fixture
    // describes by default; a test about the password login overrides it.
    sign_in_methods: ["master_key"],
    // Null, so Documentation links open docs.otari.ai; the tests about an
    // operator-configured docs site set it.
    docs_url: null,
    // Unset, like docs_url: this fixture's deployment publishes none. The
    // account-menu tests set them.
    terms_url: null,
    privacy_url: null,
    // No public website: the public catalog's logo links to the catalog.
    site_url: null,
    // Not frozen, because a fixture describes a deployment somebody can sign
    // in to; the maintenance-mode tests override it.
    maintenance_mode: false,
    // On, the setting default: the tests about a deployment that switched
    // passkeys off say so.
    passkeys_enabled: true,
    // On, the setting default, and it matches the organization_sso surface
    // this fixture publishes: the tests about a deployment that switched
    // organization SSO off set both.
    organization_oidc_enabled: true,
    // Off by default, matching a deployment that has not set public_base_url:
    // the passkey tests turn it on rather than every other test turning it off.
    passkeys_ready: false,
    // Empty by default, matching a deployment that registered no OAuth client:
    // the OAuth tests name the providers they need rather than every other test
    // clearing a list it does not care about.
    oauth_providers: [],
    // Empty, the setting default: the IP consent tests name the providers.
    ip_consent_providers: [],
    mail: "none",
    feedback_enabled: true,
    // Off, so a page test sends no connect read: the connect tests turn it on.
    platform_connect: false,
    // Off, the setting default: the workload identity tests turn it on.
    federation_member_rules: false,
    // Off by default, matching the config default; the public-catalog tests
    // turn it on.
    public_catalog: false,
    // Closed, matching the default posture: the signup tests that want
    // registration turn it on rather than every other test turning it off.
    open_signup: false,
    ...overrides,
  }
}

// ---------- tenancy ----------

const ORGANIZATION_ID = "11111111-1111-1111-1111-111111111111"

export function organization(
  overrides: Partial<Organization> = {},
): Organization {
  return {
    id: ORGANIZATION_ID,
    name: "Default Organization",
    slug: "default-organization",
    created_by_user_id: null,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: null,
    ...overrides,
  }
}

/** The caller's organization plus their standing in it, as an owner by default. */
export function organizationContext(
  overrides: Partial<OrganizationContext> = {},
): OrganizationContext {
  return {
    organization_member_id: "22222222-2222-2222-2222-222222222222",
    // The identity first boot provisions: a name (OPERATOR_FULL_NAME
    // in provisioning_service.py) and no address, since the master key is what
    // signs it in. A test about a rostered member overrides it.
    caller: {
      user_id: "33333333-3333-3333-3333-333333333333",
      email: null,
      full_name: "Operator",
      has_password: false,
      claims_deployment: true,
      signs_in_with_a_provider: false,
    },
    role: "owner",
    status: "active",
    organization: organization(),
    // Empty by default: a test that needs the caller added to a workspace names
    // it.
    workspace_memberships: [],
    // What the server answers for anyone added to every workspace there is, at
    // least an admin in each if they manage the organization. A test about an
    // owner or admin who was not added names `workspaces`.
    workspaces: (overrides.workspace_memberships ?? []).map((one) => ({
      ...one,
      role:
        ["owner", "admin"].includes(overrides.role ?? "owner") &&
        one.role !== "owner"
          ? "admin"
          : one.role,
      inherited: false,
    })),
    // True by default because the fixture models a fresh deployment whose
    // one identity is both its operator and its organization's owner, which is
    // what most tests here are about. A test about a tenant who is *not* an
    // operator says so, and that is the case that reads the organization-scoped
    // usage routes rather than the deployment-wide ones.
    deployment_operator: true,
    provider_key_encryption_available: true,
    ...overrides,
  }
}

/**
 * One row of the caller's own organization memberships, as the switcher reads them.
 *
 * The active one by default, so a single-membership fixture describes the
 * ordinary deployment: one organization, provisioned at first boot, and the
 * caller in it.
 */
export function callerOrganizationMembership(
  overrides: Partial<CallerOrganizationMembership> = {},
): CallerOrganizationMembership {
  return {
    organization_member_id: "22222222-2222-2222-2222-222222222222",
    organization: organization(),
    role: "owner",
    status: "active",
    is_active_organization: true,
    ...overrides,
  }
}

/**
 * One invitation waiting on the caller, as their own inbox lists it.
 *
 * A second organization by default, because that is the case the inbox exists
 * for: an identity already active somewhere, invited elsewhere.
 */
export function pendingOrganizationInvitation(
  overrides: Partial<PendingOrganizationInvitation> = {},
): PendingOrganizationInvitation {
  return {
    organization_member_id: "44444444-4444-4444-4444-444444444444",
    invitation_id: "55555555-5555-5555-5555-555555555555",
    organization_id: "99999999-9999-9999-9999-999999999999",
    organization_name: "Research",
    email: "invitee@example.com",
    role: "member",
    expires_at: "2026-01-08T00:00:00Z",
    created_at: "2026-01-01T00:00:00Z",
    ...overrides,
  }
}

export function organizationMember(
  overrides: Partial<OrganizationMember> = {},
): OrganizationMember {
  return {
    organization_member_id: "22222222-2222-2222-2222-222222222222",
    user_id: "33333333-3333-3333-3333-333333333333",
    // The request-plane owner this member bills through, which the server mints
    // as the identity's UUID rendered as a string. Set by default because a
    // member who can hold a key is the ordinary case; a test that is about the
    // other one passes null.
    attribution_user_id: "33333333-3333-3333-3333-333333333333",
    invitation_id: null,
    // The local operator identity has no sign-in address; a member who signed
    // up does. Both shapes have to render, so the builder ships neither and a
    // test names the one it is about.
    email: null,
    // False by default; a test about an SSO member says so.
    is_sso_account: false,
    full_name: "Operator",
    role: "owner",
    status: "active",
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: null,
    ...overrides,
  }
}

/**
 * One account as the deployment administration page lists it.
 *
 * An ordinary member by default: active, not an operator, one active
 * membership, and never signed in. Every case the page is really about (an
 * operator, the bootstrap row, the caller's own, a deactivated or a suspended
 * one) is a flag away, and stating them here would make the default row the
 * exception rather than the norm.
 */
export function deploymentUser(
  overrides: Partial<DeploymentUser> = {},
): DeploymentUser {
  return {
    id: "33333333-3333-3333-3333-333333333333",
    email: "ada@example.com",
    full_name: "Ada Lovelace",
    is_active: true,
    is_superuser: false,
    is_bootstrap_operator: false,
    is_self: false,
    last_sign_in_at: null,
    created_at: "2026-01-01T00:00:00+00:00",
    organizations: [
      {
        organization_id: ORGANIZATION_ID,
        name: "Default organization",
        slug: "default",
        role: "member",
        status: "active",
      },
    ],
    ...overrides,
  }
}

export function workspace(overrides: Partial<Workspace> = {}): Workspace {
  return {
    id: "44444444-4444-4444-4444-444444444444",
    name: "Default Workspace",
    description: null,
    organization_id: ORGANIZATION_ID,
    created_by_user_id: null,
    trace_content_enabled: false,
    trace_content_tool_output: true,
    request_mcp_servers_allowed: true,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: null,
    ...overrides,
  }
}

export function workspaceMember(
  overrides: Partial<WorkspaceMember> = {},
): WorkspaceMember {
  return {
    id: "55555555-5555-5555-5555-555555555555",
    workspace_id: "44444444-4444-4444-4444-444444444444",
    user_id: "33333333-3333-3333-3333-333333333333",
    role: "owner",
    status: "active",
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: null,
    ...overrides,
  }
}

/**
 * A ceiling on one tenancy scope, with its own counters.
 *
 * Not a variant of `budget`: a budget is a limit template with no counters,
 * replicated per person, while this pools over whatever its scope names. The
 * workspace_member ones are what a workspace's default materializes.
 */
export function scopedBudget(
  overrides: Partial<ScopedBudget> = {},
): ScopedBudget {
  return {
    id: "88888888-8888-8888-8888-888888888888",
    scope_type: "workspace_member",
    scope_id: "99999999-9999-9999-9999-999999999999",
    provider_key_id: null,
    name: null,
    // The budget this ceiling enforces. `max_budget` and the cadence below are
    // read off it and travel on the wire; they are not stored on the ceiling.
    budget_id: "77777777-7777-7777-7777-777777777777",
    max_budget: 50,
    current_spend: 0,
    reserved_spend: 0,
    // The other two axes a budget can cap, unset here so this fixture is a
    // dollars-only ceiling, which is what most of the suite is about.
    token_limit: null,
    current_tokens: 0,
    reserved_tokens: 0,
    request_limit: null,
    current_requests: 0,
    reserved_requests: 0,
    budget_duration_sec: null,
    reset_alignment: null,
    period_start: null,
    period_end: null,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    ...overrides,
  }
}

/**
 * One of the caller's organization's spend ceilings, as
 * `/organizations/me/spend-ceilings` reports it.
 *
 * The tenant-scoped view of `scopedBudget`: the same row joined onto its
 * budget, plus `manageable`, which says whether the figure is this
 * organization's to change and never whether the ceiling binds it.
 */
export function organizationSpendCeiling(
  overrides: Partial<OrganizationSpendCeiling> = {},
): OrganizationSpendCeiling {
  return {
    id: "cccccccc-1111-2222-3333-444444444444",
    scope_type: "organization",
    scope_id: ORGANIZATION_ID,
    provider_key_id: null,
    budget_id: "bbbbbbbb-1111-2222-3333-444444444444",
    name: null,
    max_budget: 250,
    current_spend: 12.5,
    reserved_spend: 0,
    token_limit: null,
    current_tokens: 0,
    reserved_tokens: 0,
    request_limit: null,
    current_requests: 0,
    reserved_requests: 0,
    budget_duration_sec: null,
    reset_alignment: "calendar_month",
    period_start: "2026-08-01T00:00:00+00:00",
    period_end: "2026-09-01T00:00:00+00:00",
    manageable: true,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    ...overrides,
  }
}

/**
 * One ceiling on the caller themselves, as
 * `/organizations/me/spend-ceilings/mine` reports it: a limit on their
 * membership of the organization unless the override says otherwise.
 */
export function ownSpendCeiling(
  overrides: Partial<OwnSpendCeiling> = {},
): OwnSpendCeiling {
  return {
    id: "cccccccc-5555-6666-7777-888888888888",
    scope_type: "org_member",
    scope_id: "22222222-2222-2222-2222-222222222222",
    provider_key_id: null,
    budget_id: "bbbbbbbb-5555-6666-7777-888888888888",
    max_budget: 40,
    current_spend: 10,
    reserved_spend: 0,
    token_limit: null,
    current_tokens: 0,
    reserved_tokens: 0,
    request_limit: null,
    current_requests: 0,
    reserved_requests: 0,
    budget_duration_sec: null,
    reset_alignment: "calendar_week",
    period_start: null,
    period_end: null,
    ...overrides,
  }
}

/** A key as either key surface reports one; both answer the same shape. */
export function apiKey(overrides: Partial<ApiKey> = {}): ApiKey {
  return {
    capture_agent_telemetry: null,
    id: "key-1",
    // NOT NULL on the server: a key always belongs to exactly one workspace.
    workspace_id: "11111111-1111-1111-1111-111111111111",
    key_prefix: "gw-AbC3dE",
    key_suffix: "7xKp",
    key_name: "ci-bot",
    user_id: "alice",
    created_at: "2026-01-01T00:00:00+00:00",
    last_used_at: null,
    expires_at: null,
    is_active: true,
    disabled_reason: null,
    operator_can_enable: true,
    allowed_models: null,
    allowed_tools: null,
    scopes: ["inference:run"],
    exclude_from_budget: false,
    reject_user_mismatch: null,
    is_service_key: false,
    is_organization_service_key: false,
    end_user_budget_id: null,
    end_user_budget_ids: [],
    metadata: {},
    ...overrides,
  }
}

/** A spending limit and its reset period, as the budgets list reports one. */
export function budget(overrides: Partial<Budget> = {}): Budget {
  return {
    budget_id: "77777777-7777-7777-7777-777777777777",
    // The deployment's own. A tenant's carries its organization, and no gateway
    // user may be held to one.
    organization_id: null,
    name: "Team standard",
    max_budget: 100,
    token_limit: null,
    request_limit: null,
    budget_duration_sec: 2_592_000,
    // The calendar cadence, which lives here rather than on the rows enforcing
    // this budget: a limit and the period it is spent over are one decision.
    reset_alignment: null,
    user_count: 0,
    total_spend: 0,
    total_reserved: 0,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    ...overrides,
  }
}

/**
 * A gateway spend row: what a key charges against.
 *
 * Shared rather than per-file because the organization roster now joins these
 * onto its members (`attribution_user_id`) to show model access and spend, so
 * more than one suite needs the shape.
 */
export function user(overrides: Partial<User> = {}): User {
  return {
    user_id: "33333333-3333-3333-3333-333333333333",
    alias: null,
    spend: 0,
    reserved: 0,
    // The other two axes the attached budget can cap, readable now so a caller
    // refused on one can see the counter that refused them.
    current_tokens: 0,
    reserved_tokens: 0,
    current_requests: 0,
    reserved_requests: 0,
    budget_id: null,
    allowed_models: null,
    allowed_tools: null,
    budget_started_at: null,
    next_budget_reset_at: null,
    blocked: false,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    metadata: {},
    ...overrides,
  }
}

export function workspaceBudgetDefault(
  overrides: Partial<WorkspaceBudgetDefault> = {},
): WorkspaceBudgetDefault {
  return {
    id: "66666666-6666-6666-6666-666666666666",
    workspace_id: "44444444-4444-4444-4444-444444444444",
    // The budget the default hands out. Name, limit and period are read off it
    // rather than stored on the default, and travel on the wire so a caller can
    // render one without fetching every budget to resolve an id.
    budget_id: "77777777-7777-7777-7777-777777777777",
    provider_key_id: null,
    name: "Default member budget",
    max_budget: 50.0,
    token_limit: null,
    request_limit: null,
    budget_duration_sec: 2_592_000,
    // The other arm of the period pair, exclusive with the one above: a default
    // whose budget snaps to a calendar boundary carries this instead.
    reset_alignment: null,
    created_at: "2026-01-01T00:00:00+00:00",
    updated_at: "2026-01-01T00:00:00+00:00",
    ...overrides,
  }
}

/** A request the setup guide reports, successful by default. */
export function activationAttempt(
  overrides: Partial<ActivationAttempt> = {},
): ActivationAttempt {
  return {
    occurred_at: "2026-01-01T00:00:00+00:00",
    request_id: "77777777-7777-7777-7777-777777777777",
    status: "success",
    provider: "openai",
    model: "openai:gpt-4o-mini",
    error_category: null,
    cost_usd: 0.000123,
    latency_ms: 412,
    ...overrides,
  }
}

/**
 * Where a workspace stands on its first request: waiting and on offer, which is
 * the state the guide exists for. A test about the payoff or a failure overrides
 * `status` and the attempt beside it.
 */
export function workspaceActivation(
  overrides: Partial<WorkspaceActivation> = {},
): WorkspaceActivation {
  return {
    status: "waiting",
    activation_attempt: null,
    latest_attempt: null,
    experience_eligible: true,
    dismissed: false,
    issued_key: null,
    ...overrides,
  }
}

export function organizationGuardrail(
  overrides: Partial<OrganizationGuardrail> = {},
): OrganizationGuardrail {
  return {
    id: "55555555-5555-5555-5555-555555555555",
    organization_id: "11111111-1111-1111-1111-111111111111",
    profile: "prompt-injection",
    // The ordinary entry: no endpoint of its own, so it is sent to the
    // deployment's guardrails URL, no credential to authenticate with, and no
    // definition of the organization's own for Otari to build and run.
    url: null,
    has_credential: false,
    definition_id: null,
    mode: "monitor",
    on: ["input"],
    on_unavailable: "block",
    validate_kwargs: null,
    enabled: true,
    applies_to_all_workspaces: false,
    workspace_ids: [],
    created_at: "2026-08-24T00:00:00+00:00",
    updated_at: "2026-08-24T00:00:00+00:00",
    ...overrides,
  }
}

export function organizationGuardrailDefinition(
  overrides: Partial<OrganizationGuardrailDefinition> = {},
): OrganizationGuardrailDefinition {
  return {
    id: "66666666-6666-6666-6666-666666666666",
    organization_id: "11111111-1111-1111-1111-111111111111",
    name: "prod-lakera",
    guardrail_name: "lakera_guard",
    enabled: true,
    // Built and running, with its one secret held and readable.
    build_state: "built",
    create_kwargs: { endpoint: "https://api.lakera.ai" },
    create_secrets: { api_key: "***" },
    secrets_decryptable: true,
    created_at: "2026-09-22T00:00:00+00:00",
    updated_at: "2026-09-22T00:00:00+00:00",
    ...overrides,
  }
}

export function organizationDomain(
  overrides: Partial<OrganizationDomain> = {},
): OrganizationDomain {
  return {
    id: "77777777-7777-7777-7777-777777777777",
    organization_id: "11111111-1111-1111-1111-111111111111",
    domain: "acme.example",
    default_role: "member",
    enabled: true,
    verification_record: "otari-domain-verification=tok-abc123",
    // Unverified by default: a claim lands inert, and a fixture that arrived
    // already proven would let a test about the pending state pass by accident.
    verified_at: null,
    proof_expires_at: null,
    created_at: "2026-08-24T00:00:00+00:00",
    updated_at: null,
    ...overrides,
  }
}

/** One of the organization's email domains, as its own SSO connection reports it. */
export function oidcConnectionDomain(
  overrides: Partial<OidcConnectionDomain> = {},
): OidcConnectionDomain {
  return {
    domain: "acme.example",
    enabled: true,
    proof_expires_at: "2099-01-01T00:00:00+00:00",
    ...overrides,
  }
}

/**
 * An organization's own bring-your-own OIDC connection, as its admins see it.
 *
 * Carries only the last four characters of the client secret, which the
 * connection never serves back.
 */
export function oidcConnection(
  overrides: Partial<OidcConnection> = {},
): OidcConnection {
  return {
    id: "88888888-8888-8888-8888-888888888888",
    issuer: "https://idp.acme.example",
    resolved_issuer: "https://idp.acme.example",
    client_id: "acme-dashboard",
    client_secret_last4: "wxyz",
    display_name: "Acme Okta",
    default_role: "member",
    enabled: true,
    discovered_at: "2026-08-24T00:00:00+00:00",
    domains: [oidcConnectionDomain()],
    ...overrides,
  }
}

/** The caller's organization's current sign-in enforcement. Off, with no exception recorded, by default. */
export function organizationSsoEnforcement(
  overrides: Partial<OrganizationSsoEnforcement> = {},
): OrganizationSsoEnforcement {
  return {
    required: false,
    break_glass_user_id: null,
    break_glass_waived: false,
    ...overrides,
  }
}

/**
 * What `GET`/`PUT`/`POST /organizations/me/sso` answer with.
 *
 * `connection` defaults to null, the state before an organization has saved
 * one, so a test about a configured connection passes it explicitly rather
 * than inheriting the happy path by accident.
 */
export function organizationSso(
  overrides: Partial<OrganizationSso> = {},
): OrganizationSso {
  return {
    connection: null,
    redirect_uri: "https://otari.example.com/auth/sso/callback",
    enforcement: organizationSsoEnforcement(),
    ...overrides,
  }
}

/** One member the preflight report samples, for recognizing who they are. */
export function organizationSsoPreflightMember(
  overrides: Partial<OrganizationSsoPreflightMember> = {},
): OrganizationSsoPreflightMember {
  return {
    user_id: "66666666-6666-6666-6666-666666666666",
    email: "member@acme.example",
    full_name: "Pat Member",
    ...overrides,
  }
}

/**
 * What `GET /organizations/me/sso/preflight` answers with.
 *
 * Nobody affected by default, the common case the design describes for a
 * young organization, so a test about the warning passes a sample explicitly.
 */
export function organizationSsoPreflight(
  overrides: Partial<OrganizationSsoPreflight> = {},
): OrganizationSsoPreflight {
  return {
    total_members: 1,
    affected_count: 0,
    affected_members: [],
    affected_members_truncated: false,
    break_glass_candidates: [],
    ...overrides,
  }
}

/**
 * One rate an organization has stored for a model.
 *
 * Open ended and in force, which is the period the rate editor opens on. A test
 * about a retired or future rate sets `effective_to` or `effective_from`.
 */
export function organizationPricingOverride(
  overrides: Partial<OrganizationPricingOverride> = {},
): OrganizationPricingOverride {
  return {
    id: "99999999-9999-9999-9999-999999999999",
    organization_id: "11111111-1111-1111-1111-111111111111",
    kind: "model",
    model_key: "openai:gpt-4o",
    input_price_per_million: 2.5,
    output_price_per_million: 10,
    cache_read_price_per_million: null,
    cache_write_price_per_million: null,
    pricing_tiers: [],
    unit: "token",
    rates: {},
    effective_from: "2026-01-01T00:00:00Z",
    effective_to: null,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  }
}

/**
 * One model an organization offers on a provider key.
 *
 * Priced from the community defaults and served, which is what the offer rule
 * produces for a model the pricing data knows: a test about an unpriced or
 * withheld model says so, because those are the states the panel has to show
 * differently.
 */
export function orgProviderModel(
  overrides: Partial<OrgProviderModel> = {},
): OrgProviderModel {
  return {
    id: "77777777-7777-7777-7777-777777777777",
    org_provider_key_id: "66666666-6666-6666-6666-666666666666",
    model: "gpt-4o",
    type: "chat",
    input_price_per_million: 2.5,
    output_price_per_million: 10,
    cache_read_price_per_million: null,
    cache_write_price_per_million: null,
    price_source: "defaults",
    pricing_id: null,
    unit: "token",
    enabled: true,
    created_at: "2026-08-24T00:00:00+00:00",
    updated_at: null,
    ...overrides,
  }
}

export function orgProviderKey(
  overrides: Partial<OrgProviderKey> = {},
): OrgProviderKey {
  return {
    id: "66666666-6666-6666-6666-666666666666",
    organization_id: "11111111-1111-1111-1111-111111111111",
    provider: "openai",
    name: "Production",
    api_base: null,
    client_args: null,
    // What a stored credential looks like coming back: the ciphertext stays on
    // the server and only the tail of the key is ever published.
    last4: "abcd",
    is_org_default: false,
    zero_data_retention: false,
    // The default is a key this deployment can actually read. A test wanting the
    // other case says so, because that is the state the dashboard has to show.
    usable: true,
    endpoint_auth_unreadable: false,
    // Never refreshed: the key offers no rows and is unnarrowed.
    offered_count: 0,
    serving_count: 0,
    archived_at: null,
    created_at: "2026-08-24T00:00:00+00:00",
    updated_at: null,
    ...overrides,
  }
}

export function workspaceProviderKeyOverride(
  overrides: Partial<WorkspaceProviderKeyOverride> = {},
): WorkspaceProviderKeyOverride {
  return {
    workspace_id: "44444444-4444-4444-4444-444444444444",
    org_provider_key_id: "66666666-6666-6666-6666-666666666666",
    // Full inheritance, which is what a workspace with no override row looks
    // like on the wire: neither flag set, and the key still resolving because
    // it is the organization's.
    is_default: false,
    disabled: false,
    is_effective_default: true,
    is_effective_enabled: true,
    usable: true,
    // Empty is the answer "every model this key serves", never "no model".
    allowed_models: [],
    zero_data_retention: false,
    ...overrides,
  }
}

export function workspaceHostedProvider(
  overrides: Partial<WorkspaceHostedProvider> = {},
): WorkspaceHostedProvider {
  return {
    provider: "gemini",
    // Full inheritance, which is every workspace's state until an admin
    // changes it: on, every model, nothing stored.
    enabled: true,
    models: null,
    customized: false,
    served_models: ["gemini-2.5-flash", "gemini-2.5-pro"],
    served_by_own_key: false,
    zero_data_retention: false,
    data_locations: [null],
    ...overrides,
  }
}

export function workspaceCodeExecutionPolicy(
  overrides: Partial<WorkspaceCodeExecutionPolicy> = {},
): WorkspaceCodeExecutionPolicy {
  return {
    workspace_id: "44444444-4444-4444-4444-444444444444",
    // The zero-rows state, which is what a workspace has until somebody sets a
    // policy: nothing configured, nothing narrowed.
    configured: false,
    sandbox_configured: true,
    // What no policy means on this deployment: on, as on a default one.
    default_enabled: true,
    // The default deployment has curated no images, so a workspace may pin
    // none. `available_tools` is what this deployment's sandbox serves, which
    // is one tool today, not the wider vocabulary a policy may be written in.
    allowed_images: [],
    available_tools: ["code_execution"],
    enabled: true,
    default_purpose_hint: null,
    max_iterations: null,
    exec_timeout_s: null,
    image: null,
    tools: null,
    executor: null,
    created_at: null,
    updated_at: null,
    ...overrides,
  }
}

export function workspaceWebSearchConfig(
  overrides: Partial<WorkspaceWebSearchConfig> = {},
): WorkspaceWebSearchConfig {
  return {
    workspace_id: "44444444-4444-4444-4444-444444444444",
    // The zero-rows state, which is what a workspace has until somebody sets
    // one: nothing configured, nothing narrowed.
    configured: false,
    web_search_configured: true,
    // What no row means on this deployment: on, as on a default one.
    default_enabled: true,
    enabled: true,
    max_results: null,
    purpose_hint: null,
    allowed_domains: null,
    blocked_domains: null,
    provider_options: null,
    search_executor: null,
    fetch_executor: null,
    created_at: null,
    updated_at: null,
    ...overrides,
  }
}

export function workspaceMcpServer(
  overrides: Partial<WorkspaceMcpServer> = {},
): WorkspaceMcpServer {
  return {
    id: "55555555-5555-5555-5555-555555555555",
    workspace_id: "44444444-4444-4444-4444-444444444444",
    scope: "workspace",
    name: "github",
    url: "https://mcp.example.com/github",
    purpose_hint: null,
    // Null is how "no allow-list" is stored, which is the neutral state a
    // builder wants. Not interchangeable with `[]`, which admits no tool.
    allowed_tools: null,
    enabled: true,
    // What every key of the workspace may call: everything, as a create
    // defaults to.
    everyone_tools: ["*"],
    read_tools: [],
    // A builder that names read tools is a manager's labels; one that names
    // none follows the server, as a fresh row does.
    read_tools_from_server: overrides.read_tools === undefined,
    needs_setup: false,
    // The token is write-only, so this is all a response ever says about it.
    has_token: false,
    // One workspace token for every caller, as a create defaults to.
    credential_mode: "shared",
    oauth_client_id: null,
    has_oauth_client_secret: false,
    // Reached only by a request that names it, as a create defaults to.
    attach_by_default: false,
    // Never checked, which is how a row stored before checks existed reads.
    health: null,
    created_at: "2026-08-01T00:00:00+00:00",
    updated_at: "2026-08-01T00:00:00+00:00",
    ...overrides,
  }
}

/**
 * A workspace's own copy of a server, as the fold step reads it: a Personal
 * server in Beta with one person who keeps their sign-in.
 */
export function mcpServerFoldCandidate(
  overrides: Partial<McpServerFoldCandidate> = {},
): McpServerFoldCandidate {
  return {
    server_id: "88888888-8888-8888-8888-888888888888",
    workspace_id: "77777777-7777-7777-7777-777777777777",
    workspace_name: "Beta",
    name: "github",
    credential_mode: "per_user",
    enabled: true,
    same_credential: true,
    signed_in: 1,
    keep_sign_in: 1,
    sign_in_again: 0,
    switch_account: 0,
    replaces_shared_credential: false,
    ...overrides,
  }
}

/** A server the MCP catalog lists. */
export function mcpCatalogServer(
  overrides: Partial<McpCatalogServer> = {},
): McpCatalogServer {
  return {
    id: "66666666-6666-6666-6666-666666666666",
    name: "io.example/sentry",
    title: "Sentry",
    description: "Read issues and events.",
    url: "https://mcp.sentry.example/mcp",
    requires_token: false,
    website_url: null,
    icon_url: null,
    logo_url: null,
    logo_tone: null,
    publisher_kind: "vendor",
    version: "1.0.0",
    source: "registry",
    ...overrides,
  }
}

/** The catalog's sync status on a deployment that has never synced. */
export function mcpCatalogSyncStatus(
  overrides: Partial<McpCatalogSyncStatus> = {},
): McpCatalogSyncStatus {
  return {
    mode: "manual",
    running: false,
    requested: false,
    outcome: null,
    error: null,
    started_at: null,
    finished_at: null,
    last_completed_at: null,
    next_sync_at: null,
    pages: 0,
    fetched: 0,
    kept: 0,
    removed: 0,
    server_count: 0,
    is_stale: true,
    next_request_at: null,
    ...overrides,
  }
}

export function workspaceMcpServerHealth(
  overrides: Partial<WorkspaceMcpServerHealth> = {},
): WorkspaceMcpServerHealth {
  return {
    status: "healthy",
    checked_at: "2026-08-01T00:00:00+00:00",
    error: null,
    http_status: null,
    tool_count: 2,
    missing_allowed_tools: [],
    tools: ["list_issues", "get_issue"],
    ...overrides,
  }
}

/**
 * One exception on a server's access list: a key's, allowing every tool, by
 * default. A user's grant names no key, and a test about one says so.
 */
export function workspaceMcpServerGrant(
  overrides: Partial<WorkspaceMcpServerGrant> = {},
): WorkspaceMcpServerGrant {
  return {
    id: "88888888-8888-8888-8888-888888888888",
    subject: "key",
    api_key_id: "key-1",
    key_name: "ci-bot",
    key_active: true,
    user_id: "33333333-3333-3333-3333-333333333333",
    tools: ["*"],
    created_at: "2026-08-01T00:00:00+00:00",
    updated_at: "2026-08-01T00:00:00+00:00",
    ...overrides,
  }
}

/** The update check as a new install reports it: nobody has answered yet. */
export function updateCheckStatus(
  overrides: Partial<UpdateCheckStatus> = {},
): UpdateCheckStatus {
  return {
    enabled: null,
    answered_by: null,
    preset_by: null,
    current_version: "v0.30.1",
    checkable: true,
    install_id: "2f1c7e0e-8a43-4f53-9a6e-2c1d4f1e9b70",
    endpoint: "https://api.otari.ai/api/v1/update-checks",
    last_checked_at: null,
    next_check_at: null,
    latest_version: null,
    release_url: null,
    update_available: false,
    advisories: [],
    ...overrides,
  }
}

/** A group of subagent decisions with no money in it. */
export function savingsAmounts(
  overrides: Partial<SavingsAmounts> = {},
): SavingsAmounts {
  return {
    decisions: 0,
    with_outcome: 0,
    measured: 0,
    estimated: 0,
    baseline_cost: 0,
    actual_cost: 0,
    router_cost: 0,
    gross_saved: 0,
    net_saved: 0,
    ...overrides,
  }
}

/**
 * What the subagent router saved: six recommendations, four priced, one never
 * reported and one that could not be priced.
 */
export function subagentSavings(
  overrides: Omit<Partial<SubagentSavings>, "totals"> & {
    totals?: Partial<SubagentSavingsTotals>
  } = {},
): SubagentSavings {
  const { totals, ...rest } = overrides
  return {
    recommender_available: true,
    totals: {
      ...savingsAmounts({
        decisions: 6,
        with_outcome: 5,
        measured: 1,
        estimated: 3,
        baseline_cost: 8.1,
        actual_cost: 2.5,
        router_cost: 0.1,
        gross_saved: 5.6,
        net_saved: 5.5,
      }),
      no_outcome: 1,
      unpriced: 1,
      router_unanswered: 0,
      ...totals,
    },
    measured: savingsAmounts({
      decisions: 1,
      with_outcome: 1,
      measured: 1,
      baseline_cost: 2,
      actual_cost: 1,
      gross_saved: 1,
      net_saved: 1,
    }),
    estimated: savingsAmounts({
      decisions: 4,
      with_outcome: 4,
      estimated: 3,
      baseline_cost: 6.1,
      actual_cost: 1.5,
      router_cost: 0.08,
      gross_saved: 4.6,
      net_saved: 4.52,
    }),
    series: [
      {
        ...savingsAmounts({
          decisions: 6,
          with_outcome: 5,
          measured: 1,
          estimated: 3,
          baseline_cost: 8.1,
          actual_cost: 2.5,
          router_cost: 0.1,
          gross_saved: 5.6,
          net_saved: 5.5,
        }),
        bucket_start: "2026-11-20T00:00:00Z",
      },
    ],
    by_agent_type: [
      {
        ...savingsAmounts({
          decisions: 4,
          with_outcome: 3,
          measured: 1,
          estimated: 1,
          baseline_cost: 3,
          actual_cost: 1.2,
          router_cost: 0.04,
          gross_saved: 1.8,
          net_saved: 1.76,
        }),
        agent_type: "Explore",
      },
      {
        ...savingsAmounts({
          decisions: 1,
          with_outcome: 1,
          estimated: 1,
          baseline_cost: 0.1,
          actual_cost: 0.3,
          router_cost: 0.01,
          gross_saved: -0.2,
          net_saved: -0.21,
        }),
        agent_type: "Plan",
      },
    ],
    by_swap: [
      {
        ...savingsAmounts({
          decisions: 3,
          with_outcome: 3,
          estimated: 3,
          baseline_cost: 6.1,
          actual_cost: 1.5,
          router_cost: 0.07,
          gross_saved: 4.6,
          net_saved: 4.53,
        }),
        baseline_model: "anthropic:claude-opus-5",
        ran_on: "claude-haiku-5",
      },
      {
        ...savingsAmounts({ decisions: 1, with_outcome: 1, router_cost: 0.01 }),
        baseline_model: "opus",
        ran_on: "claude-haiku-5",
      },
    ],
    ...rest,
  }
}

/** One branch's receipt: $4.20 over two sessions on `feat/receipts` of `acme/api`. */
export function receipt(overrides: Partial<Receipt> = {}): Receipt {
  return {
    repo: "acme/api",
    branch: "feat/receipts",
    cost: 4.2,
    requests: 30,
    sessions: 2,
    tokens: 12_000,
    first_activity: "2026-12-10T09:00:00+00:00",
    last_activity: "2026-12-12T17:30:00+00:00",
    ...overrides,
  }
}

/** The signed-in person's budget for a branch: $5 set by them, $1.50 spent. */
export function taskBudget(overrides: Partial<TaskBudget> = {}): TaskBudget {
  return {
    spent_usd: 1.5,
    limit_usd: 5,
    source: "set",
    suggested_usd: null,
    history_tasks: 0,
    ...overrides,
  }
}

/** One session under a receipt. */
export function receiptSession(
  overrides: Partial<ReceiptSession> = {},
): ReceiptSession {
  return {
    trace_id: "trace-1",
    user_id: "u-wei",
    user_alias: "wei@example.com",
    cost: 3,
    requests: 20,
    tokens: 9_000,
    first_activity: "2026-12-12T16:00:00+00:00",
    last_activity: "2026-12-12T17:30:00+00:00",
    ...overrides,
  }
}

/** A branch's cost by model and by session, as the detail read answers it. */
export function receiptDetail(
  overrides: Partial<ReceiptDetail> = {},
): ReceiptDetail {
  return {
    repo: "acme/api",
    branch: "feat/receipts",
    cost: 4.2,
    requests: 30,
    tokens: 12_000,
    by_model: [
      { model: "claude-opus-5", cost: 3.5, requests: 10, tokens: 8_000 },
      { model: "claude-haiku-5", cost: 0.7, requests: 20, tokens: 4_000 },
    ],
    sessions: [receiptSession()],
    ...overrides,
  }
}
