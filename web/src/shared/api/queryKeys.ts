/**
 * Every query key the dashboard uses, and the cadences and options that ride
 * with them.
 *
 * One module, deliberately, and the one rule this split must not break. The
 * keys are not per-domain facts: 109 invalidations across the hooks reach 39 of
 * them, because a write in one domain changes a read in another (an alias shows
 * up as a model, a role change invalidates a roster but not the context that
 * gated it). A key declared next to its own hooks would either be duplicated or
 * be imported back across domains, which is the circular import the no-barrel
 * rule exists to prevent. The comments below are the reasoning for which keys
 * are deliberately kept apart; read them before adding one.
 */

// Registered third-party apps, separate from dashboard sign-in providers.
export const OAUTH_APPS = "oauth-apps"
export const MODELS = "models"
// The same selectors as MODELS, folded by model and priced for the viewer. Its
// own key so the two reads can be cached apart, and every pricing mutation
// invalidates both: a rate change moves a row in each.
export const CATALOG = "catalog"
export const PRICING = "pricing"
export const SETTINGS = "settings"
export const MAIL_SETTINGS = "mail-settings"
export const MAINTENANCE_MODE = "maintenance-mode"
export const COUNTRY_DATABASE = "country-database"
export const RATE_LIMIT_RULES = "rate-limit-rules"
// One indexed single-row read, and only while the settings page is mounted.
export const MAINTENANCE_MODE_POLL_MS = 30_000
export const TOOL_SETTINGS = "tool-settings"
export const TOOLS = "tools"
// The caller's organization's memory switch. A workspace's own sits under its WORKSPACES key.
export const ORGANIZATION_MEMORY = "organization-memory"
// The memory providers the operator connected, the ones the organization connected
// itself, and the organization's choice among them. A workspace's own choice sits
// under its WORKSPACES key.
export const MEMORY_PROVIDERS = "memory-providers"
export const ORGANIZATION_MEMORY_PROVIDERS = "organization-memory-providers"
export const ORGANIZATION_MEMORY_PROVIDER = "organization-memory-provider"
export const SEARCH_TOOLS = "search-tools"
export const SEARCH_PROVIDERS = "search-providers"
// The guardrails service's own profile list, keyed apart from TOOL_SETTINGS
// even though `guardrails_url` is where it is read from: the catalog is the
// remote service's answer, so a settings save that changes that URL invalidates
// it, while every other tool-settings write must not re-dial the sidecar.
export const GUARDRAIL_PROFILES = "guardrail-profiles"
// The guardrails this gateway can build itself. Kept apart from
// GUARDRAIL_PROFILES for the opposite reason: this one is a property of the
// installed library and moves only on a redeploy, so pointing `guardrails_url`
// at another service must not invalidate it.
export const BUILTIN_GUARDRAIL_CATALOG = "builtin-guardrail-catalog"
// Both carry the surface they were read from and the workspace they were scoped
// to as trailing key segments, so the deployment-wide list and its tenant-scoped
// sibling share a head that one invalidation covers. See `useRoutingScope`.
export const ALIASES = "aliases"
export const ROUTING_POLICIES = "routing-policies"
export const AUTOMATIC_FALLBACKS = "automatic-fallbacks"
// Not under ROUTING_POLICIES: `useRoutingSyncing` holds every Save while that
// head is fetching, and a plan being compiled is no reason to.
export const ROUTING_EXPLAIN = "routing-explain"
// Deliberately not nested under MODELS: pricing mutations invalidate that key,
// and a price change cannot alter which models a provider serves. Sharing the
// key would fire a live provider call on every save.
export const DISCOVERABLE = "discoverable"
export const PROVIDERS = "providers"
export const PROVIDER_HEALTH = "provider-health"
// Not PROVIDER_HEALTH: that asks each provider to list its models, while this
// is the stored result of a completion sent to every offering on a schedule.
export const HEALTH_CHECKS = "health-checks"
// A run is started by a worker that polls every 15 seconds, so the page polls
// at the same pace while it is open.
export const HEALTH_CHECKS_POLL_MS = 15_000
// The catalog of remote MCP servers: its search, its Popular shelf and its sync
// status, under one head, since a sync changes them all.
export const MCP_CATALOG = "mcp-catalog"
// A sync is started by a worker that polls once a minute and stores a page at
// a time, so the status is worth re-reading this often only while one is
// running or waiting to start.
export const MCP_CATALOG_SYNC_POLL_MS = 5_000
// Members' requests for a catalog server, the segment after a workspace's own
// key: `[WORKSPACES, id, MCP_SERVER_REQUESTS, "mine" | "pending", ...page]`.
export const MCP_SERVER_REQUESTS = "mcp-server-requests"
export const UPDATE_CHECK = "update-check"
export const BUILD = "build"
export const GATEWAY_LIVENESS = "gateway-liveness"
export const KEYS = "keys"
// One key's federation rules. Its own root rather than a child of KEYS: a key
// edit invalidates KEYS, and that changes nothing about which identities may
// stand in for the key.
export const FEDERATION_RULES = "federation-rules"
// A service key's end users, which requests create rather than key edits, so
// also a root of its own.
export const KEY_END_USERS = "key-end-users"
export const BUDGETS = "budgets"
export const SCOPED_BUDGETS = "scoped-budgets"
export const USERS = "users"
export const USAGE = "usage"
export const TRACES = "traces"
export const ORGANIZATIONS = "organizations"
// The caller's standing in the organization they are acting in. Composed here
// rather than spelled at the hook, because two things outside that hook address
// this one read: switching organization writes the context it was answered with
// straight into it, and the spend-ceilings read binds its role gate to whatever
// object is cached under it.
export const ORGANIZATION_CONTEXT = [ORGANIZATIONS, "context"] as const
// Deliberately its own key rather than a child of ORGANIZATIONS: switching
// organizations invalidates both, but a role change invalidates only the roster,
// and nesting would re-read the context (and every page gated on it) as well.
export const ORGANIZATION_MEMBERS = "organization-members"
// Its own key, not nested under the members list: an invitation writes no
// membership, so inviting, canceling and resending touch this list alone.
export const ORGANIZATION_INVITATIONS = "organization-invitations"
export const DEPLOYMENT_ADMIN = "deployment-admin"
// The providers the deployment serves on its own keys, and below it each one's
// offered models: a catalog sweep touches every provider at once, so one
// invalidation of the root covers the list and every open panel.
export const HOSTED_PROVIDERS = "hosted-providers"
// Not under HOSTED_PROVIDERS: a pending read asks otari.ai, so a provider edit
// must not fire one.
export const PLATFORM_CONNECT = "platform-connect"
// What a provider says it serves on the stored key, and what a catalog update
// would do. Both dial the upstream, so neither sits under HOSTED_PROVIDERS: every
// save there would re-dial, and the preview would refetch while its confirm
// dialog is still open, asking every provider a second time.
export const HOSTED_PROVIDER_AVAILABLE_MODELS =
  "hosted-provider-available-models"
export const HOSTED_CATALOG_UPDATE_PREVIEW = "hosted-catalog-update-preview"
// A price sync's dry run, apart for a like reason: the apply invalidates
// HOSTED_PROVIDERS, which would ask for the preview again under the open dialog.
export const HOSTED_PRICE_RESET_PREVIEW = "hosted-price-reset-preview"
// The decision models that pick a subagent's model. One root: switching one on
// switches the others off on the server, so every write refetches the list.
export const AGENT_RECOMMENDERS = "agent-recommenders"
// What the subagent router saved, read per window and scope.
export const SUBAGENT_SAVINGS = "subagent-savings"
// What each branch cost, read per window and scope; one branch's detail is a child.
export const RECEIPTS = "receipts"
export const MEMORY_PROVIDER_USAGE = "memory-provider-usage"
// The signed-in identity read on its own (`GET /v1/auth/profile`), for a caller
// the organization context cannot describe because it has no organization. Not
// a child of ORGANIZATIONS: switching organization does not change who you are.
export const PROFILE = "profile"
// Its own key rather than a child of ORGANIZATIONS, for the reason the members
// key is: the organization context is read on nearly every page, and a rate
// edit should not make all of them refetch.
export const ORGANIZATION_PRICING = "organization-pricing"
// The organization's own budgets and ceilings, keyed apart from BUDGETS and
// SCOPED_BUDGETS above: those are the deployment-wide reads, which answer 403
// to a tenant, so one key for both would serve a cached operator answer to an
// admin and invalidate reads neither caller can make.
export const ORGANIZATION_BUDGETS = "organization-budgets"
export const ORGANIZATION_SPEND_CEILINGS = "organization-spend-ceilings"
export const ORGANIZATION_GUARDRAILS = "organization-guardrails"
// What each guardrail is, apart from where it runs. No mandate field changes
// when a definition does, so a definition write leaves the mandates alone.
export const ORGANIZATION_GUARDRAIL_DEFINITIONS =
  "organization-guardrail-definitions"
// The organization's own upstream provider credentials. Its own key for the
// reason the two above have one: this is read by one page, and a credential
// edit has no business refetching the organization context every page reads.
export const ORGANIZATION_PROVIDER_KEYS = "organization-provider-keys"
// The provider and model maker lists that apply across the organization. Its
// own root so a save invalidates the catalog and the lists without touching
// the organization context every page reads.
export const ORGANIZATION_PROVIDER_FILTERS = "organization-provider-filters"
// The organization's own search and fetch keys, for the same reason: one page
// reads them. A write also moves each workspace's view of them, which sits
// under WORKSPACES, so the hooks invalidate that view by name.
export const ORGANIZATION_WEB_SEARCH_KEYS = "organization-web-search-keys"
// The organization's own MCP servers, and below each one its connected users
// and how each workspace reaches it. Its own root for the reason the keys above
// have one; a write also moves what each workspace reaches, which sits under
// WORKSPACES and PLAYGROUND, so the hooks invalidate that view by name.
export const ORGANIZATION_MCP_SERVERS = "organization-mcp-servers"
// The models an organization offers on one of its provider keys. Its own root
// key rather than a child of ORGANIZATION_PROVIDER_KEYS: making a key default or
// archiving one does not move a model row, and nesting would refetch every open
// panel on each of those writes. Scoped per key below the root, because a page
// can have one key's panel open at a time and the others must not refetch.
export const ORGANIZATION_PROVIDER_MODELS = "organization-provider-models"
// What a provider says it serves on a stored credential. The DISCOVERABLE rule
// one scope down: answering dials the upstream, so it must not share a head with
// anything a price or a toggle invalidates, or every save would re-dial.
export const ORGANIZATION_PROVIDER_AVAILABLE_MODELS =
  "organization-provider-available-models"
// The organization's email-domain claims. Its own key for the same reason:
// one page reads it, and claiming a domain has no bearing on anything else.
export const ORGANIZATION_DOMAINS = "organization-domains"
// The organization's own bring-your-own OIDC connection. Its own key: one page
// reads it, and saving, testing or removing it has no bearing on anything else.
export const ORGANIZATION_SSO = "organization-sso"
// Who enabling that connection's enforcement would affect. A member linking
// changes this count, so it invalidates independently of the connection
// itself.
export const ORGANIZATION_SSO_PREFLIGHT = "organization-sso-preflight"
export const WORKSPACES = "workspaces"
// The first-request setup guide's state. Its own key rather than a child of
// WORKSPACES: the guide polls while it is on screen, and nesting it would make
// every one of those ticks invalidate (or be invalidated by) the workspace list
// and its rosters.
export const ACTIVATION = "workspace-activation"
// The Playground's own reads, all four of them under one key because they are
// one page's state and nothing outside that page reads or writes them: the
// caller's retention consent, their saved transcripts, their rated comparisons,
// their pinned models, and the tools menu's availability. Scoped per workspace
// below the root where the answer is per workspace (consent is not: it is about
// what this deployment stores about a person, so it is asked once).
//
// Deliberately not nested under WORKSPACES, which the workspace tool-policy
// reads are: those are the same rows the Tools pages edit, so a save there has
// to invalidate them, while nothing an operator edits changes a transcript
// somebody saved. Nesting would make every workspace write refetch the page's
// whole history.
export const PLAYGROUND = "playground"

// The signed-in identity's own passkeys. Its own key and not a child of any
// organization key: a passkey belongs to a person, not to the organization they
// happen to be acting in, and switching organizations does not change the list.
export const PASSKEYS = "passkeys"

// The signed-in identity's own access tokens, a person's like its passkeys.
export const ACCESS_TOKENS = "access-tokens"

// Whether a mailed reset or verification link can still be used, read once on
// arrival. Keyed by the link's kind and token, and never invalidated: using the
// link moves the page to its success state rather than back to this check.
export const MAILED_LINK_STATUS = "mailed-link-status"

// How often an open tab asks whether the app it is running is still the one the
// gateway serves. Cheap (a hash of one small file) and only while the tab is
// open, so a minute keeps a deploy from going unnoticed for long.
export const BUILD_POLL_MS = 60_000
// How often the liveness probe behind `useGatewayUnreachable` asks again while
// the gateway is not answering: often enough that the alarm clears within a few
// seconds of it coming back.
export const GATEWAY_LIVENESS_RECHECK_MS = 5_000

// The four queries below are backed by provider or models.dev fan-out
// gateway-side. That is cached and refreshed in the background now, so they are
// normally fast, but they are the ones that go slow when a provider does. The
// global default retries a failed query twice (see provider.tsx), which would
// turn one slow failure into three sequential ones and hold a browser
// connection slot for the whole time; on HTTP/1.1 (6 sockets per origin) enough
// of those queue every other request behind them, including the POST an
// operator just clicked. Failing once and showing the error is the honest
// behavior, and it frees the socket.
export const NO_RETRY = { retry: false } as const

/**
 * The workspace a query reads, declared on its `meta` for the one reader that
 * has to find such queries: switching organization marks the ones keyed on a
 * workspace of the organization just left as stale without refetching them
 * (`useSwitchOrganization`). Declared rather than searched for in the key,
 * because a key also holds ids that are not workspaces (a trace's own id), and
 * a key's shape differs per domain. `""` is no workspace.
 */
export function workspaceMeta(workspaceId: string | null | undefined): {
  workspaceId: string
} {
  return { workspaceId: workspaceId ?? "" }
}
