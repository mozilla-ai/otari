import {
  hashKey,
  keepPreviousData,
  type Query,
  type QueryClient,
  type UseQueryResult,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query"
import type {
  AcceptedInvitation,
  BulkInvitations,
  BulkInviteOrganizationMembersRequest,
  CallerOrganizationMembership,
  CallerWorkspace,
  CreateOrganizationDomainRequest,
  CreateOrganizationRequest,
  CreateOrgProviderKeyRequest,
  InvitationFacts,
  InvitationTokenRequest,
  InviteOrganizationMemberRequest,
  IssuedInvitation,
  OfferOrgProviderModelRequest,
  OidcConnectionEnabledRequest,
  OidcConnectionRequest,
  Organization,
  OrganizationContext,
  OrganizationDomain,
  OrganizationInvitation,
  OrganizationInvitations,
  OrganizationMember,
  OrganizationMembers,
  OrganizationProviderFiltersPublic,
  OrganizationProviderFiltersRequest,
  OrganizationSso,
  OrganizationSsoEnforcementRequest,
  OrganizationSsoPreflight,
  OrgProviderAvailableModels,
  OrgProviderKey,
  OrgProviderModel,
  OrgProviderModels,
  OrgProviderModelsRefresh,
  SwitchOrganizationRequest,
  UpdateOrganizationDomainRequest,
  UpdateOrganizationMemberRequest,
  UpdateOrganizationRequest,
  UpdateOrgProviderKeyRequest,
  UpdateOrgProviderModelRequest,
} from "@/client"
import { ApiError, apiFetch, longRequestSignal } from "@/shared/api/client"
import { fetchAllPaged } from "@/shared/api/paging"
import {
  AUTOMATIC_FALLBACKS,
  CATALOG,
  KEYS,
  MODELS,
  NO_RETRY,
  ORGANIZATION_CONTEXT,
  ORGANIZATION_DOMAINS,
  ORGANIZATION_INVITATIONS,
  ORGANIZATION_MEMBERS,
  ORGANIZATION_PROVIDER_AVAILABLE_MODELS,
  ORGANIZATION_PROVIDER_FILTERS,
  ORGANIZATION_PROVIDER_KEYS,
  ORGANIZATION_PROVIDER_MODELS,
  ORGANIZATION_SSO,
  ORGANIZATION_SSO_PREFLIGHT,
  ORGANIZATIONS,
  WORKSPACES,
} from "@/shared/api/queryKeys"
import { isReadOnScreen } from "@/shared/api/warmed"

/** The context key as React Query addresses it, for a filter that excludes it. */
const ORGANIZATION_CONTEXT_HASH = hashKey(ORGANIZATION_CONTEXT)

/** What a caller with no organization reads as the context's error. */
const NO_ORGANIZATION = new ApiError(404, "Organization not found")

// The organization the caller's identity is pointed at, and their standing in
// it. Every tenancy page reads it first: it names the tenant on screen and
// decides whether the management controls are offered at all. Read often and
// changed rarely, so it is cached for a minute like the other management lists.
//
// `enabled` is for the one page that renders ahead of a session: the public
// catalog has no organization to ask about, and asking would 401 into the
// sign-out handler.
//
// A 404 is an identity with no active membership anywhere (see
// `isNoOrganizationError`). It is an answer rather than a failure, so it is
// cached as `null` and never retried, and callers still see it as that 404.
// Cached as an error instead, a refetch would clear it: React Query puts an
// errored query with no data back to pending, the shell reads the gap as an
// outage and fails open onto operator rows, and any rereads in a loop make the
// whole chrome flicker. Any other failure keeps the dashboard's retry policy.
export function useOrganizationContext(
  enabled = true,
): UseQueryResult<OrganizationContext> {
  const query = useQuery({
    queryKey: ORGANIZATION_CONTEXT,
    queryFn: async (): Promise<OrganizationContext | null> => {
      try {
        return await apiFetch<OrganizationContext>("/organizations/me")
      } catch (error) {
        if (isNoOrganizationError(error)) return null
        throw error
      }
    },
    staleTime: 60_000,
    enabled,
  })
  return asContextResult(query)
}

const NULL_AS_ERROR_OVERRIDES: Record<string, unknown> = {
  error: NO_ORGANIZATION,
  isError: true,
  isLoadingError: true,
  isSuccess: false,
  status: "error",
}

// The cached `null` as callers see it, wrapped in a Proxy so TanStack Query's
// per-property render tracking stays intact. A later failure wins over the 404
// it followed: React Query keeps the last data beside a refetch error, and that
// outage is not an answer about membership.
function asContextResult(
  result: UseQueryResult<OrganizationContext | null>,
): UseQueryResult<OrganizationContext> {
  return new Proxy(result as unknown as UseQueryResult<OrganizationContext>, {
    get(target, prop, receiver) {
      if (prop === "refetch") {
        return (options?: Parameters<typeof result.refetch>[0]) =>
          result.refetch(options).then(asContextResult)
      }
      const data = Reflect.get(target, "data", receiver)
      if (data !== null) {
        return Reflect.get(target, prop, receiver)
      }
      if (prop === "data") {
        return undefined
      }
      if (
        typeof prop === "string" &&
        prop in NULL_AS_ERROR_OVERRIDES &&
        !Reflect.get(target, "isError", receiver)
      ) {
        return NULL_AS_ERROR_OVERRIDES[prop]
      }
      return Reflect.get(target, prop, receiver)
    },
  })
}

/**
 * Whether a failed context read means the caller belongs to no organization.
 *
 * `/organizations/me` answers 404 for a signed-in identity with no active
 * membership: somebody who declined their only invitation, or who signed up or
 * signed in before accepting one.
 */
export function isNoOrganizationError(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404
}

/**
 * What the organization context says about whether the caller operates the
 * deployment, as one of five answers rather than a boolean.
 *
 * `"unavailable"` is the read having failed with nothing cached to fall back
 * on. It is kept apart from `"not-operator"` because the two call for opposite
 * behavior: a resolved no withholds the operator surface silently, while a
 * failed read cannot say whether anything is being withheld from its owner.
 *
 * `"no-organization"` is the one failure that is an answer: the server said
 * the caller belongs to no organization, so there is nothing to operate and
 * nothing to fail open onto.
 */
export type DeploymentOperatorAnswer =
  | "operator"
  | "not-operator"
  | "no-organization"
  | "pending"
  | "unavailable"

/**
 * Derive the answer from the context query.
 *
 * Cached data wins over a later failed refetch. `isFetched` rather than
 * `isError` marks a failure, because a query that errored with no data goes
 * back to pending on its next fetch, and a caller that read that as "still
 * loading" would swap pages on every retry. An older gateway that omits the
 * field reads as not an operator.
 */
export function deploymentOperatorAnswer(query: {
  data?: OrganizationContext
  error?: unknown
  isFetched: boolean
}): DeploymentOperatorAnswer {
  if (query.data) {
    return query.data.deployment_operator === true ? "operator" : "not-operator"
  }
  if (!query.isFetched) {
    return "pending"
  }
  return isNoOrganizationError(query.error) ? "no-organization" : "unavailable"
}

/**
 * `isOperator` fails open on an unavailable answer: the server 403s a
 * non-operator anyway, while failing closed would hide an operator's controls.
 * False while pending; `isSettled` is for a caller that must wait.
 */
export function useDeploymentOperator(enabled = true): {
  answer: DeploymentOperatorAnswer
  isOperator: boolean
  isSettled: boolean
} {
  const answer = deploymentOperatorAnswer(useOrganizationContext(enabled))
  return {
    answer,
    isOperator: answer === "operator" || answer === "unavailable",
    isSettled: answer !== "pending",
  }
}

// Off the membership context because `/settings` 403s for an owner. Fails
// closed on error and open while loading; a missing field (an older gateway)
// reads as configured.
export function useProviderKeyEncryption() {
  const context = useOrganizationContext()
  return context.data
    ? context.data.provider_key_encryption_available !== false
    : !context.isError
}

// The deployment's `max_api_key_lifetime_days`, 0 where it sets no limit. Read
// off the membership context for the reason `useProviderKeyEncryption` is:
// `/settings` reports it too, but only to an operator.
export function useKeyLifetimeDays(): number {
  return useOrganizationContext().data?.max_api_key_lifetime_days ?? 0
}

// The organizations the caller is an active member of, which is what the
// organization half of the scope switcher renders. Its own read rather than a
// field on the context: the context is one organization, and a switcher needs
// the list. Cached for the same minute, because they move at the same rate.
export function useOrganizationMemberships() {
  return useQuery({
    queryKey: [ORGANIZATIONS, "memberships"],
    queryFn: () =>
      fetchAllPaged<CallerOrganizationMembership>(
        "/organizations/me/memberships",
      ),
    staleTime: 60_000,
    // Same guard as `useInFlightRequests`: a
    // gateway older than this bundle does not serve this route (the process may
    // not have restarted onto the build that ships it), which no retry fixes;
    // the switcher falls back to stating the one organization the context names.
    retry: (failureCount, error) =>
      !(error instanceof ApiError && error.status === 404) && failureCount < 3,
  })
}

// Creating one makes the caller its owner and provisions a default workspace,
// and deliberately does not switch into it: the switcher chains this with
// `useSwitchOrganization` so the two steps stay separately reportable.
export function useCreateOrganization() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateOrganizationRequest) =>
      apiFetch<Organization>("/organizations", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      // The membership list has a new row; nothing else has changed, because
      // the caller is still acting in the organization they were in.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

/**
 * The workspaces the caller is a member of: every one, for an organization owner
 * or admin. A server that predates `workspaces` sends only the ones they were
 * added to.
 */
export function openableWorkspaces(
  context: OrganizationContext | undefined,
): readonly CallerWorkspace[] {
  return (
    context?.workspaces ??
    (context?.workspace_memberships ?? []).map((one) => ({
      ...one,
      inherited: false,
    }))
  )
}

// Switching moves `users.active_organization_id`, which is what every scoped
// read on the server resolves through, so *everything* cached here is about
// the organization just left. Hence an invalidation with no key rather than a
// list of them: enumerating the affected keys would mean keeping that list in
// step with every future query, and the one it missed would render another
// organization's rows under this one's name.
//
// The context is the exception to the invalidation: it is what the switch (or
// the delete) answers with, and what a role gate reads. Queries keyed on one of the
// left organization's workspaces are invalidated without a refetch.
function enterOrganization(
  queryClient: QueryClient,
  context: OrganizationContext,
) {
  const leftWorkspaceIds = openableWorkspaces(
    queryClient.getQueryData<OrganizationContext>(ORGANIZATION_CONTEXT),
  ).map((one) => one.workspace_id)
  // A query keyed on a workspace of the organization just left stays
  // mounted under that id until the selection follows the new context on
  // the next render, so refetching it here asks for a workspace the caller
  // no longer acts in and earns a 404. It is only marked stale, and the
  // page asks for the new workspace once the selection moves. Such a query
  // is found by the workspace it declares (`workspaceMeta`), not by
  // searching its key, which also holds ids that are not workspaces.
  const isKeyedOnLeftWorkspace = (query: Query) => {
    const workspaceId = query.meta?.workspaceId
    return (
      typeof workspaceId === "string" &&
      workspaceId !== "" &&
      leftWorkspaceIds.includes(workspaceId)
    )
  }
  const isContext = (query: Query) =>
    query.queryHash === ORGANIZATION_CONTEXT_HASH
  // A read-ahead or disabled observer would hand the left organization's answer
  // to the next page that opens.
  queryClient.removeQueries({
    predicate: (query) => !isContext(query) && !isReadOnScreen(query),
  })
  // The invalidation below replaces neither a first read in flight nor the
  // context, so either could answer late for the organization left.
  void queryClient.cancelQueries({
    predicate: (query) =>
      isContext(query) ||
      (query.state.data === undefined && !isKeyedOnLeftWorkspace(query)),
  })
  // Written before the invalidation below, so queries gated on the role decide
  // against the new organization rather than the one just left.
  queryClient.setQueryData(ORGANIZATION_CONTEXT, context)
  void queryClient.invalidateQueries({
    predicate: (query) => !isContext(query) && !isKeyedOnLeftWorkspace(query),
  })
  void queryClient.invalidateQueries({
    predicate: isKeyedOnLeftWorkspace,
    refetchType: "none",
  })
}

export function useSwitchOrganization() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (organizationId: string) => {
      // Typed against the generated request rather than written inline, so a
      // field the gateway renames fails here instead of on the wire. The
      // parameter stays a bare id: both call sites have one, not a body.
      const body: SwitchOrganizationRequest = {
        organization_id: organizationId,
      }
      return apiFetch<OrganizationContext>("/organizations/me/switch", {
        method: "POST",
        body: JSON.stringify(body),
      })
    },
    onSuccess: (context) => enterOrganization(queryClient, context),
  })
}

// Deleting the active organization moves the caller into another one on the
// server, and answers with that one's context, so the cache is left exactly as
// a switch leaves it.
export function useDeleteOrganization() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () =>
      apiFetch<OrganizationContext>("/organizations/me", { method: "DELETE" }),
    onSuccess: (context) => enterOrganization(queryClient, context),
  })
}

export function useOrganizationMembers(enabled = true) {
  return useQuery({
    queryKey: [ORGANIZATION_MEMBERS],
    queryFn: () =>
      fetchAllPaged<OrganizationMember>("/organizations/me/members"),
    staleTime: 60_000,
    enabled,
  })
}

/** One of the three ways a membership ends, as the wire spells it. */
export type EndedReason = NonNullable<OrganizationMember["ended_reason"]>

export function useOrganizationMembersPage(
  page: number,
  pageSize: number,
  endedReason: EndedReason | "" = "",
  enabled = true,
) {
  const reason = endedReason ? `&ended=${encodeURIComponent(endedReason)}` : ""
  return useQuery({
    queryKey: [ORGANIZATION_MEMBERS, "page", page, pageSize, endedReason],
    queryFn: () =>
      apiFetch<OrganizationMembers>(
        `/organizations/me/members?skip=${page * pageSize}&limit=${pageSize}${reason}`,
      ),
    enabled,
    staleTime: 60_000,
    placeholderData: keepPreviousData,
  })
}

export function useUpdateOrganization() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: UpdateOrganizationRequest) =>
      apiFetch<OrganizationContext>("/organizations/me", {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}
export function useUpdateOrganizationMember() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      id,
      body,
    }: {
      id: string
      body: UpdateOrganizationMemberRequest
    }) =>
      apiFetch<OrganizationMember>(
        `/organizations/me/members/${encodeURIComponent(id)}`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      // The server turns off keys a suspended member or a viewer may not use.
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
      // The caller may have changed their own role, which is what the page
      // gates its controls on.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

export function useRemoveOrganizationMember() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) =>
      apiFetch<void>(`/organizations/me/members/${encodeURIComponent(id)}`, {
        method: "DELETE",
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      // The server turns off keys a suspended member or a viewer may not use.
      void queryClient.invalidateQueries({ queryKey: [KEYS] })
      // A suspended member keeps their workspace rows, so every roster that
      // resolves a name through the organization list is now stale.
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the
      // organization context, not from this key, so a roster change that moves
      // the caller in or out of a workspace has to refresh it too.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

/**
 * Restore a membership an owner or admin removed.
 *
 * Refused for a membership whose holder refused the invitation, or whose offer was
 * withdrawn before anybody answered, so the error is shown rather than prevented.
 */
export function useRestoreOrganizationMember() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (id: string) =>
      apiFetch<OrganizationMember>(
        `/organizations/me/members/${encodeURIComponent(id)}/restore`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      // The workspace rows a removal left in place confer access again, so every
      // list built from them is now stale.
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspaces` on the organization
      // context rather than from this key.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

/** A deadline already past still needs one read to clear the refusal it carries. */
const RESEND_SETTLE = 5_000

/**
 * How long until a refused resend on this page becomes available, or false when
 * none is waiting on a clock.
 *
 * A refusal of `too_soon` names the time it lifts, and nothing on the read path
 * re-asks the question, so the row would otherwise offer a resend it already
 * allows.
 */
export function untilNextResend(
  page: { data: readonly OrganizationInvitation[] } | undefined,
): number | false {
  const waits = (page?.data ?? [])
    .map((one) => one.resend.available_at)
    .filter((at) => at !== null)
    .map((at) => Date.parse(at) - Date.now())
  return waits.length === 0
    ? false
    : Math.max(RESEND_SETTLE, Math.min(...waits))
}

// The most addresses the invitations list matches in one request, which is
// also how many one bulk invitation takes.
/** The most addresses one request may name, as the server counts them. */
export const MAX_ADDRESSES = 100

function invitationsPath(params: {
  skip: number
  limit: number
  workspaceId?: string
  emails?: readonly string[]
}): string {
  const query = new URLSearchParams({
    skip: String(params.skip),
    limit: String(params.limit),
  })
  if (params.workspaceId) query.set("workspace_id", params.workspaceId)
  for (const email of params.emails ?? []) query.append("email", email)
  return `/organizations/me/member-invitations?${query}`
}

// What this organization has invited and nobody has answered. The route caps
// `limit` at its own page size, so a walk over every page is refused. With
// `workspaceId`, only those that bring someone into that workspace: the one
// form an owner or admin of a workspace may read without managing the
// organization.
export function useOrganizationInvitations(
  {
    skip,
    limit,
    workspaceId = "",
  }: { skip: number; limit: number; workspaceId?: string },
  enabled = true,
) {
  return useQuery({
    queryKey: [ORGANIZATION_INVITATIONS, skip, limit, workspaceId],
    queryFn: () =>
      apiFetch<OrganizationInvitations>(
        invitationsPath({ skip, limit, workspaceId }),
      ),
    placeholderData: keepPreviousData,
    staleTime: 60_000,
    refetchInterval: (query) => untilNextResend(query.state.data),
    enabled,
  })
}

/** The addresses a lookup asked about, beside what it found for them. */
export interface InvitationsTo {
  addresses: readonly string[]
  invitations: readonly OrganizationInvitation[]
}

// The invitations to these addresses, at most `MAX_ADDRESSES` of them. With
// `workspaceId`, only those that bring someone into that workspace. The answer
// names the addresses it covers, so while a new set loads the previous answer
// stays in place and says which addresses it does not cover yet.
export function useOrganizationInvitationsTo(
  addresses: readonly string[],
  workspaceId = "",
) {
  const asked = [...new Set(addresses.map((one) => one.trim().toLowerCase()))]
    .sort()
    .slice(0, MAX_ADDRESSES)
  return useQuery({
    queryKey: [ORGANIZATION_INVITATIONS, "to", workspaceId, asked],
    queryFn: async (): Promise<InvitationsTo> => {
      const page = await apiFetch<OrganizationInvitations>(
        invitationsPath({
          skip: 0,
          limit: MAX_ADDRESSES,
          workspaceId,
          emails: asked,
        }),
      )
      return { addresses: asked, invitations: page.data }
    },
    placeholderData: keepPreviousData,
    refetchInterval: (query) =>
      untilNextResend(
        query.state.data && { data: query.state.data.invitations },
      ),
    enabled: asked.length > 0,
  })
}

// Inviting writes an invitation and no membership, so the members list is
// unchanged.
export function useInviteOrganizationMember() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: InviteOrganizationMemberRequest) =>
      apiFetch<IssuedInvitation>("/organizations/me/member-invitations", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_INVITATIONS],
      })
    },
  })
}

// Each address is invited or refused on its own, so the call succeeds even where
// every one was refused.
export function useBulkInviteOrganizationMembers() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: BulkInviteOrganizationMembersRequest) =>
      apiFetch<BulkInvitations>("/organizations/me/member-invitations/bulk", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_INVITATIONS],
      })
    },
  })
}

// Sending again mints a fresh link and deadline, which stops the old link
// working. The entry's `resend` says beforehand whether this caller may ask.
export function useResendOrganizationMemberInvitation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (invitationId: string) =>
      apiFetch<IssuedInvitation>(
        `/organizations/me/member-invitations/${encodeURIComponent(invitationId)}/resend`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_INVITATIONS],
      })
    },
  })
}

// Canceling leaves nothing behind, so the same address can be invited again.
export function useCancelOrganizationMemberInvitation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (invitationId: string) =>
      apiFetch<void>(
        `/organizations/me/member-invitations/${encodeURIComponent(invitationId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_INVITATIONS],
      })
    },
  })
}

// Reading a link needs no session: the token is the caller's whole credential.
// A link that opens nothing answers 404, so apiFetch never bounces the session.
export function useValidateInvitation(token: string) {
  return useQuery({
    queryKey: ["invitation-preview", token],
    // POST with the token in the body, not a GET with it in the URL: the
    // token is a bearer credential, and a URL is what an access log or an
    // intermediate proxy routinely retains.
    queryFn: () =>
      apiFetch<InvitationFacts>("/invitations/validate", {
        method: "POST",
        body: JSON.stringify({ token }),
      }),
    // An empty token (a malformed link) is never worth a round trip: the
    // server would only answer "not found" for what the client can already
    // see is missing.
    enabled: token.length > 0,
    retry: false,
  })
}

// Accepting needs a session: a token says which invitation is answered, not who
// joins.
export function useAcceptInvitation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: InvitationTokenRequest) =>
      apiFetch<AcceptedInvitation>("/invitations/accept", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => {
      // Accepting moves the caller's active organization, as switching does, so
      // every read taken against the one they left answers for the wrong one.
      // Listing the keys instead would miss each one added later.
      void queryClient.invalidateQueries()
    },
  })
}

// Declining needs no session either, and ends the link. The inviting
// organization reads nothing that changes.
export function useDeclineInvitation() {
  return useMutation({
    mutationFn: (body: InvitationTokenRequest) =>
      apiFetch<void>("/invitations/decline", {
        method: "POST",
        body: JSON.stringify(body),
      }),
  })
}

// Unauthenticated: the gateway answers 400, 429 or 503, never 401, so the
// session bounce cannot fire, and there is no session cache to invalidate.

// Claims a roster identity by setting its password, then mails a verification
// link. The response is the same sentence whether the address was unknown,
// already claimed, or genuinely just claimed, so nothing here may branch on it.

/**
 * Refresh what one write to a provider key actually moved.
 *
 * Both flags default off, because both are expensive in their own way.
 * Refetching every key's model list is what the separate root key exists to
 * avoid (see `queryKeys.ts`), and only a write that moves a model row earns it.
 * The catalog is the other: creating a key offers its whole model list,
 * archiving one withdraws what it served, restoring one brings it back,
 * deleting one takes its rows, and a re-entered credential makes an unusable key
 * usable again.
 */
function invalidateOrgProviderKeys(
  queryClient: ReturnType<typeof useQueryClient>,
  { offeredModels = false, catalog = false } = {},
): void {
  void queryClient.invalidateQueries({
    queryKey: [ORGANIZATION_PROVIDER_KEYS],
  })
  if (offeredModels) {
    void queryClient.invalidateQueries({
      queryKey: [ORGANIZATION_PROVIDER_MODELS],
    })
  }
  invalidateWorkspaceProviderFilters(queryClient)
  // Every key write, a default included: which key serves decides which
  // offerings a workspace requiring zero data retention may fall back to.
  void queryClient.invalidateQueries({ queryKey: [AUTOMATIC_FALLBACKS] })
  if (catalog) {
    void queryClient.invalidateQueries({ queryKey: [MODELS] })
    void queryClient.invalidateQueries({ queryKey: [CATALOG] })
  }
}

// Every model write moves three reads: this key's panel, and both catalog
// surfaces, because an offered model appears in the listing carrying its price
// and a withdrawn one leaves it. The same three `invalidateOrganizationPricing`
// moves, for the same reason.
function invalidateOrgProviderModels(
  queryClient: ReturnType<typeof useQueryClient>,
  keyId: string,
): void {
  void queryClient.invalidateQueries({
    queryKey: [ORGANIZATION_PROVIDER_MODELS, keyId],
  })
  void queryClient.invalidateQueries({ queryKey: [MODELS] })
  void queryClient.invalidateQueries({ queryKey: [CATALOG] })
  void queryClient.invalidateQueries({ queryKey: [AUTOMATIC_FALLBACKS] })
}

// Not `/hosted-providers`, which is the deployment's. Owner/admin-only, so a
// page a member can reach passes `enabled` false.
export function useOrgProviderKeys(enabled = true) {
  return useQuery({
    queryKey: [ORGANIZATION_PROVIDER_KEYS],
    queryFn: () =>
      fetchAllPaged<OrgProviderKey>("/organizations/me/provider-keys", {
        include_archived: "true",
      }),
    staleTime: 60_000,
    enabled,
  })
}

// A workspace's read carries the organization's lists and which keys they keep out.
function invalidateWorkspaceProviderFilters(
  queryClient: ReturnType<typeof useQueryClient>,
): void {
  void queryClient.invalidateQueries({
    queryKey: [WORKSPACES],
    predicate: ({ queryKey }) => queryKey[2] === "provider-filters",
  })
}

// The provider and model maker lists that apply across the organization.
// Owner/admin-only, so a page a member can reach passes `enabled` false.
export function useOrganizationProviderFilters(enabled = true) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [ORGANIZATION_PROVIDER_FILTERS],
    queryFn: () =>
      apiFetch<OrganizationProviderFiltersPublic>(
        "/organizations/me/provider-filters",
      ),
    staleTime: 60_000,
    // Another tab can save the lists; the app turns focus refetches off.
    refetchOnWindowFocus: "always",
    enabled,
  })
}

/** Save the organization's provider and model maker lists. */
export function useSetOrganizationProviderFilters() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: OrganizationProviderFiltersRequest) =>
      apiFetch<OrganizationProviderFiltersPublic>(
        "/organizations/me/provider-filters",
        { method: "PUT", body: JSON.stringify(body) },
      ),
    onError: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_PROVIDER_FILTERS],
      })
    },
    onSuccess: (filters, body) => {
      queryClient.setQueryData<OrganizationProviderFiltersPublic>(
        [ORGANIZATION_PROVIDER_FILTERS],
        (current) =>
          body.expected_version && current?.version !== body.expected_version
            ? current
            : filters,
      )
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_PROVIDER_FILTERS],
      })
      invalidateWorkspaceProviderFilters(queryClient)
      void queryClient.invalidateQueries({ queryKey: [MODELS] })
      void queryClient.invalidateQueries({ queryKey: [CATALOG] })
      void queryClient.invalidateQueries({ queryKey: [AUTOMATIC_FALLBACKS] })
    },
  })
}

export function useCreateOrgProviderKey() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateOrgProviderKeyRequest) =>
      apiFetch<OrgProviderKey>("/organizations/me/provider-keys", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () =>
      // The create offers everything the credential reaches, so the whole
      // catalog moves with it.
      invalidateOrgProviderKeys(queryClient, {
        offeredModels: true,
        catalog: true,
      }),
  })
}

export function useUpdateOrgProviderKey() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      keyId,
      body,
    }: {
      keyId: string
      body: UpdateOrgProviderKeyRequest
    }) =>
      apiFetch<OrgProviderKey>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
    onSuccess: () =>
      // No offered row moves, but the catalog can: a key whose credential will
      // not decrypt is unusable, and an unusable key contributes nothing
      // (`organization_model_access.key_is_usable`), so re-entering a working
      // one puts its models back.
      invalidateOrgProviderKeys(queryClient, { catalog: true }),
  })
}

// Archiving also clears the organization default, and setting one clears it on
// whichever key held it, so every one of these four re-reads the whole list
// rather than patching the row it acted on.
export function useArchiveOrgProviderKey() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (keyId: string) =>
      apiFetch<OrgProviderKey>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/archive`,
        { method: "POST" },
      ),
    onSuccess: () =>
      // Archiving withdraws what the key served without touching its rows.
      invalidateOrgProviderKeys(queryClient, { catalog: true }),
  })
}

export function useRestoreOrgProviderKey() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (keyId: string) =>
      apiFetch<OrgProviderKey>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/restore`,
        { method: "POST" },
      ),
    onSuccess: () =>
      // Restoring serves them again.
      invalidateOrgProviderKeys(queryClient, { catalog: true }),
  })
}

export function useSetOrgProviderKeyDefault() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (keyId: string) =>
      apiFetch<OrgProviderKey>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/default`,
        { method: "POST" },
      ),
    onSuccess: () =>
      // Which key dispatches, not which models exist.
      invalidateOrgProviderKeys(queryClient),
  })
}

export function useUnsetOrgProviderKeyDefault() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (keyId: string) =>
      apiFetch<OrgProviderKey>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/default`,
        { method: "DELETE" },
      ),
    onSuccess: () => invalidateOrgProviderKeys(queryClient),
  })
}

// Permanent, and the API accepts it only for a key that is already archived.
export function useDeleteOrgProviderKey() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (keyId: string) =>
      apiFetch<{ message: string }>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () =>
      // The rows cascade away with the key.
      invalidateOrgProviderKeys(queryClient, {
        offeredModels: true,
        catalog: true,
      }),
  })
}

// An organization's email-domain claims.
//
// Every mutation invalidates the whole list rather than patching its row.
// Verifying is the reason: it is the one call whose answer the server decides
// (the TXT lookup either finds the record or does not), so a cache patched from
// the request body would show a claim as verified that is not.

export function useOrganizationDomains(enabled = true) {
  return useQuery({
    queryKey: [ORGANIZATION_DOMAINS],
    queryFn: () =>
      apiFetch<{ data: OrganizationDomain[]; count: number }>(
        "/organizations/me/domains",
      ),
    staleTime: 60_000,
    enabled,
  })
}

function invalidateOrganizationDomains(
  queryClient: ReturnType<typeof useQueryClient>,
) {
  void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_DOMAINS] })
  // The SSO settings name the domains that admit sign-in, so a domain removed,
  // paused or newly proven leaves that read describing admission it no longer
  // grants until it is asked again.
  void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_SSO] })
}

export function useCreateOrganizationDomain() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: CreateOrganizationDomainRequest) =>
      apiFetch<OrganizationDomain>("/organizations/me/domains", {
        method: "POST",
        body: JSON.stringify(body),
      }),
    onSuccess: () => invalidateOrganizationDomains(queryClient),
  })
}

export function useUpdateOrganizationDomain() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      domainId,
      body,
    }: {
      domainId: string
      body: UpdateOrganizationDomainRequest
    }) =>
      apiFetch<OrganizationDomain>(
        `/organizations/me/domains/${encodeURIComponent(domainId)}`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
    onSuccess: () => invalidateOrganizationDomains(queryClient),
  })
}

export function useVerifyOrganizationDomain() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (domainId: string) =>
      apiFetch<OrganizationDomain>(
        `/organizations/me/domains/${encodeURIComponent(domainId)}/verify`,
        { method: "POST" },
      ),
    onSuccess: () => invalidateOrganizationDomains(queryClient),
  })
}

export function useDeleteOrganizationDomain() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (domainId: string) =>
      apiFetch<{ message: string }>(
        `/organizations/me/domains/${encodeURIComponent(domainId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => invalidateOrganizationDomains(queryClient),
  })
}

// An organization's own bring-your-own OIDC connection, for signing in through
// an identity provider the organization administers rather than Otari's own
// sign-in methods. `redirect_uri` is served alongside the connection, so the
// one read also tells an admin what to register before saving anything.
//
// There is no partial update: saving replaces the whole connection. The client
// secret may be left out to keep the stored one, which is refused unless the
// issuer and the client ID are both unchanged.

export function useOrganizationSso(enabled = true) {
  return useQuery({
    queryKey: [ORGANIZATION_SSO],
    queryFn: () => apiFetch<OrganizationSso>("/organizations/me/sso"),
    staleTime: 60_000,
    enabled,
  })
}

// Returned rather than discarded, so a mutation settles only once the refetch has landed: a
// caller that remounts on success would otherwise re-read the value it just replaced.
function invalidateOrganizationSso(
  queryClient: ReturnType<typeof useQueryClient>,
) {
  return queryClient.invalidateQueries({ queryKey: [ORGANIZATION_SSO] })
}

// Storing, removing or enforcing a connection each move who enforcement would affect. Testing one
// moves nothing.
function invalidateOrganizationSsoAndPreflight(
  queryClient: ReturnType<typeof useQueryClient>,
) {
  return Promise.all([
    invalidateOrganizationSso(queryClient),
    queryClient.invalidateQueries({ queryKey: [ORGANIZATION_SSO_PREFLIGHT] }),
  ])
}

export function useSaveOrganizationSso() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: OidcConnectionRequest) =>
      apiFetch<OrganizationSso>("/organizations/me/sso", {
        method: "PUT",
        body: JSON.stringify(body),
      }),
    onSuccess: () => invalidateOrganizationSsoAndPreflight(queryClient),
  })
}

// Pausing a connection leaves who enforcement would affect alone: that report counts members by
// the links they hold, which no change here moves.
export function useSetOrganizationSsoEnabled() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: OidcConnectionEnabledRequest) =>
      apiFetch<OrganizationSso>("/organizations/me/sso", {
        method: "PATCH",
        body: JSON.stringify(body),
      }),
    onSuccess: () => invalidateOrganizationSso(queryClient),
  })
}

export function useTestOrganizationSso() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () =>
      apiFetch<OrganizationSso>("/organizations/me/sso/test", {
        method: "POST",
      }),
    onSuccess: () => invalidateOrganizationSso(queryClient),
  })
}

export function useDeleteOrganizationSso() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () =>
      apiFetch<void>("/organizations/me/sso", { method: "DELETE" }),
    onSuccess: () => invalidateOrganizationSsoAndPreflight(queryClient),
  })
}

// Who requiring sign-in through the connection would affect today: every
// active member holding no sign-in link to it. Read before the enforcement
// toggle is offered, and short-lived, since a member linking moves the count.
// Keyed on the organization, unlike the reads around it. This report names the members who would
// lose access, and a key shared across organizations serves the previous one's report while the
// new one is still being fetched, so the page would show one organization's people to another and
// offer an owner from it. The settings beside it carry no names and recover on the same refetch.
export function useOrganizationSsoPreflight(enabled = true) {
  const context = useOrganizationContext(enabled)
  const organizationId = context.data?.organization.id ?? null
  return useQuery({
    queryKey: [ORGANIZATION_SSO_PREFLIGHT, organizationId],
    queryFn: () =>
      apiFetch<OrganizationSsoPreflight>("/organizations/me/sso/preflight"),
    staleTime: 15_000,
    // Withheld until the organization is settled, so the report cannot be read under one key and
    // then attributed to another.
    enabled: enabled && organizationId !== null,
  })
}

export function useSetOrganizationSsoEnforcement() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: OrganizationSsoEnforcementRequest) =>
      apiFetch<void>("/organizations/me/sso/enforcement", {
        method: "PUT",
        body: JSON.stringify(body),
      }),
    onSuccess: () => invalidateOrganizationSsoAndPreflight(queryClient),
  })
}

// The models an organization offers on one of its provider keys, and what each
// currently costs it. Paged on the server, because one provider can list several
// hundred models.
//
// `placeholderData` follows `useOrganizationPricing`'s shape rather than a bare
// `keepPreviousData`, and the difference is load-bearing here: the key id is
// part of the query key, so `keepPreviousData` would paint one provider's models
// under another provider's name for a frame every time a different row is
// expanded.
export function useOrgProviderModels(
  keyId: string,
  page: number,
  pageSize: number,
  /** One kind of model (`ModelType`, or `unknown`); empty for every kind. */
  type = "",
  /** Only models whose name contains this text; empty for every model. */
  search = "",
  /** Only served models, or only withheld ones; undefined for both. */
  served: boolean | undefined = undefined,
  enabled = true,
) {
  return useQuery({
    queryKey: [
      ORGANIZATION_PROVIDER_MODELS,
      keyId,
      page,
      pageSize,
      type,
      search,
      served,
    ],
    queryFn: () =>
      apiFetch<OrgProviderModels>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/models?skip=${page * pageSize}&limit=${pageSize}${type ? `&type=${encodeURIComponent(type)}` : ""}${search ? `&search=${encodeURIComponent(search)}` : ""}${served === undefined ? "" : `&enabled=${served}`}`,
      ),
    staleTime: 60_000,
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === keyId ? previous : undefined,
    enabled,
  })
}

// What the provider says it serves on the stored credential. Answering means
// dialing the upstream, so it is fetched only while the add-model form is open
// and held for a minute: one dial per form visit, not one per re-render.
export function useOrgProviderAvailableModels(keyId: string, enabled: boolean) {
  return useQuery({
    ...NO_RETRY,
    queryKey: [ORGANIZATION_PROVIDER_AVAILABLE_MODELS, keyId],
    queryFn: () =>
      apiFetch<OrgProviderAvailableModels>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/available-models`,
      ),
    staleTime: 60_000,
    enabled,
  })
}

export function useOfferOrgProviderModel(keyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: OfferOrgProviderModelRequest) =>
      apiFetch<OrgProviderModel>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/models`,
        { method: "POST", body: JSON.stringify(body) },
      ),
    onSuccess: () => invalidateOrgProviderModels(queryClient, keyId),
  })
}

export function useSetOrgProviderModelEnabled(keyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: ({
      modelId,
      ...body
    }: { modelId: string } & UpdateOrgProviderModelRequest) =>
      apiFetch<OrgProviderModel>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/models/${encodeURIComponent(modelId)}`,
        { method: "PATCH", body: JSON.stringify(body) },
      ),
    onSuccess: () => invalidateOrgProviderModels(queryClient, keyId),
  })
}

export function useWithdrawOrgProviderModel(keyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (modelId: string) =>
      apiFetch<{ message: string }>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/models/${encodeURIComponent(modelId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => invalidateOrgProviderModels(queryClient, keyId),
  })
}

// Both refreshes carry `longRequestSignal`, as the deployment pricing preview
// does: one re-dials the provider and the other walks the community dataset per
// model, and neither fits the default request budget.
export function useRefreshOrgProviderModels(keyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () =>
      apiFetch<OrgProviderModelsRefresh>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/models/refresh`,
        { method: "POST", signal: longRequestSignal() },
      ),
    onSuccess: () => {
      invalidateOrgProviderModels(queryClient, keyId)
      // The dial's answer is fresher than whatever the picker last cached.
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATION_PROVIDER_AVAILABLE_MODELS, keyId],
      })
    },
  })
}

export function useRefreshOrgProviderModelPricing(keyId: string) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () =>
      apiFetch<OrgProviderModelsRefresh>(
        `/organizations/me/provider-keys/${encodeURIComponent(keyId)}/pricing/refresh`,
        { method: "POST", signal: longRequestSignal() },
      ),
    // Not the available-models key: this one never asks the provider anything.
    onSuccess: () => invalidateOrgProviderModels(queryClient, keyId),
  })
}

// A workspace's code-execution policy over the deployment-wide sandbox. One
// object or none, so it is a plain read rather than a paged list, and it is
// nested under the workspaces key for the same reason the budget defaults are.
