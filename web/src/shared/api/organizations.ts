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
  AcceptedMembership,
  AcceptInvitationRequest,
  AcceptInvitationResult,
  BulkInviteOrganizationMembersRequest,
  BulkInviteOrganizationMembersResult,
  CallerOrganizationMembership,
  CreateOrganizationDomainRequest,
  CreateOrganizationRequest,
  CreateOrgProviderKeyRequest,
  InvitationPreview,
  InviteOrganizationMemberRequest,
  InviteOrganizationMemberResult,
  OfferOrgProviderModelRequest,
  OidcConnectionEnabledRequest,
  OidcConnectionRequest,
  Organization,
  OrganizationContext,
  OrganizationDomain,
  OrganizationMember,
  OrganizationMembers,
  OrganizationSso,
  OrganizationSsoEnforcementRequest,
  OrganizationSsoPreflight,
  OrgProviderAvailableModels,
  OrgProviderKey,
  OrgProviderModel,
  OrgProviderModels,
  OrgProviderModelsRefresh,
  PendingOrganizationInvitation,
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
  MODELS,
  NO_RETRY,
  ORGANIZATION_CONTEXT,
  ORGANIZATION_DOMAINS,
  ORGANIZATION_MEMBERS,
  ORGANIZATION_PROVIDER_AVAILABLE_MODELS,
  ORGANIZATION_PROVIDER_KEYS,
  ORGANIZATION_PROVIDER_MODELS,
  ORGANIZATION_SSO,
  ORGANIZATION_SSO_PREFLIGHT,
  ORGANIZATIONS,
  WORKSPACES,
} from "@/shared/api/queryKeys"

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
 * Whether to treat the caller as a deployment operator, for every page, rail
 * row and scope hook that asks (otari#876).
 *
 * `isOperator` **fails open** on an unavailable answer. Every deployment-wide
 * route it gates refuses a non-operator with a 403 that names the reason, so
 * offering the surface costs a tenant a refusal during the outage, while
 * withholding it would silently take an operator's controls away with nothing
 * on screen saying why. It is false while the answer is pending, so nothing
 * deployment-wide is asked for and then refused on an ordinary first paint;
 * `isSettled` is for a caller that must wait rather than render that window.
 *
 * Client-side only: it decides what to offer, and the server still authorizes
 * every request.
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

// Whether the deployment can encrypt a provider credential at rest, i.e. whether
// OTARI_SECRET_KEY is set on the server. Both provider-key pages gate their add
// control on it, so the rule lives here rather than twice.
//
// Read off the membership context rather than `/settings`, which reports the
// same fact as `secret_key_configured` but is operator-only: an organization
// owner is not one, so that query 403s for the whole tenant-facing audience and
// a refusal used to read as "the key is missing" (#839).
//
// Fails closed on an error and open while the context is still loading, so the
// control does not flicker to disabled on first paint. An older gateway omits
// the field, and a present-but-missing value reads as configured because those
// gateways never gated on it.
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
  const leftWorkspaceIds = (
    queryClient.getQueryData<OrganizationContext>(ORGANIZATION_CONTEXT)
      ?.workspace_memberships ?? []
  ).map((membership) => membership.workspace_id)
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
  // Written, not invalidated, and written first: the invalidation below is
  // where every query decides whether to refetch, and one gated on the role
  // in here would decide it against the organization just left, asking for
  // a read the new one refuses (otari#1300). Refetching the context instead
  // would hold the caller's new role a round trip behind the reads already
  // being made in it.
  queryClient.setQueryData(ORGANIZATION_CONTEXT, context)
  void queryClient.invalidateQueries({
    predicate: (query) =>
      query.queryHash !== ORGANIZATION_CONTEXT_HASH &&
      !isKeyedOnLeftWorkspace(query),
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

/**
 * One page of the roster, with the total.
 *
 * The rows carry their own workspaces, ceilings and spend since otari#1381, so
 * the members table can ask for a page rather than reading the roster to join
 * six other collections against it.
 *
 * Separate from `useOrganizationMembers` rather than replacing it: that one
 * still answers the two readers who genuinely want every row, a label lookup
 * and a candidate list, and both are tracked elsewhere (otari#1380).
 */
export function useOrganizationMembersPage(
  page: number,
  pageSize: number,
  endedReason: EndedReason | "" = "",
) {
  const reason = endedReason ? `&ended=${encodeURIComponent(endedReason)}` : ""
  return useQuery({
    queryKey: [ORGANIZATION_MEMBERS, "page", page, pageSize, endedReason],
    queryFn: () =>
      apiFetch<OrganizationMembers>(
        `/organizations/me/members?skip=${page * pageSize}&limit=${pageSize}${reason}`,
      ),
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
      // A suspended member keeps their workspace rows, so every roster that
      // resolves a name through the organization list is now stale.
      void queryClient.invalidateQueries({ queryKey: [WORKSPACES] })
      // The switcher reads its list from `workspace_memberships` on the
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
      // The switcher reads its list from `workspace_memberships` on the organization
      // context rather than from this key.
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

// The dashboard's one write path onto the roster: lands `invited`, and the
// response carries `accept_link` only when `mail_sent` is false, for the
// operator to share themselves, and never to a non-operator where signup is open.
export function useInviteOrganizationMember() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: InviteOrganizationMemberRequest) =>
      apiFetch<InviteOrganizationMemberResult>(
        "/organizations/me/member-invitations",
        { method: "POST", body: JSON.stringify(body) },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

// Several addresses in one call: each is invited or refused on its own, and
// every invited entry carries its own `mail_sent` and accept link.
export function useBulkInviteOrganizationMembers() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (body: BulkInviteOrganizationMembersRequest) =>
      apiFetch<BulkInviteOrganizationMembersResult>(
        "/organizations/me/member-invitations/bulk",
        { method: "POST", body: JSON.stringify(body) },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

// A new link for a pending or expired invitation: the old one stops working,
// and the new one is emailed, or comes back to share when it was not.
export function useReissueOrganizationMemberInvitation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (invitationId: string) =>
      apiFetch<InviteOrganizationMemberResult>(
        `/organizations/me/member-invitations/${encodeURIComponent(invitationId)}/reissue`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
    },
  })
}

export function useRevokeOrganizationMemberInvitation() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (invitationId: string) =>
      apiFetch<void>(
        `/organizations/me/member-invitations/${encodeURIComponent(invitationId)}`,
        { method: "DELETE" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATION_MEMBERS] })
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

// The invitee's own inbox: which organizations are waiting on the signed-in
// identity. Its own read rather than a field on the memberships list, which is
// filtered to `active` on the server precisely because an `invited` membership
// is not somewhere the caller may act yet.
//
// Keyed under ORGANIZATIONS so accepting, declining, or switching invalidates
// it along with the rest of the tenancy cache. Same 404 guard as
// `useOrganizationMemberships`: a gateway older than this bundle does not serve
// this route, which no retry fixes, and the entry point that reads the count treats a failure as "nothing
// waiting" rather than showing an error in the chrome.
export function usePendingOrganizationInvitations(enabled = true) {
  return useQuery({
    queryKey: [ORGANIZATIONS, "pending-memberships"],
    queryFn: () =>
      fetchAllPaged<PendingOrganizationInvitation>(
        "/organizations/me/pending-memberships",
      ),
    staleTime: 60_000,
    retry: (failureCount, error) =>
      !(error instanceof ApiError && error.status === 404) && failureCount < 3,
    enabled,
  })
}

// Accepting lands a second *active* membership, which is a new row in the
// switcher, so the whole tenancy prefix goes rather than only the inbox key.
// Not `invalidateQueries()` with no key, unlike `useSwitchOrganization`:
// accepting does not move `active_organization_id`, so everything cached for
// the organization the caller is still acting in stays valid.
export function useAcceptPendingMembership() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (organizationMemberId: string) =>
      apiFetch<AcceptedMembership>(
        `/organizations/me/pending-memberships/${encodeURIComponent(
          organizationMemberId,
        )}/accept`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: [ORGANIZATIONS] })
    },
  })
}

// Declining suspends a membership in an organization the caller was never
// active in, so the only list that changes is the inbox itself.
export function useDeclinePendingMembership() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (organizationMemberId: string) =>
      apiFetch<{ message: string }>(
        `/organizations/me/pending-memberships/${encodeURIComponent(
          organizationMemberId,
        )}/decline`,
        { method: "POST" },
      ),
    onSuccess: () => {
      void queryClient.invalidateQueries({
        queryKey: [ORGANIZATIONS, "pending-memberships"],
      })
    },
  })
}

// The accept-invitation page's two calls. Both hit routes the server never
// gates on a session or the master key: the token in the emailed link is the
// caller's whole credential, and the gateway answers 404/400 for a bad one,
// never 401, so apiFetch's session-bounce never triggers here.
export function useValidateInvitation(token: string) {
  return useQuery({
    queryKey: ["invitation-preview", token],
    // POST with the token in the body, not a GET with it in the URL: the
    // token is a bearer credential, and a URL is what an access log or an
    // intermediate proxy routinely retains.
    queryFn: () =>
      apiFetch<InvitationPreview>("/invitations/validate", {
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

export function useAcceptInvitation() {
  return useMutation({
    mutationFn: (body: AcceptInvitationRequest) =>
      apiFetch<AcceptInvitationResult>("/invitations/accept", {
        method: "POST",
        body: JSON.stringify(body),
      }),
  })
}

// The public auth flows (otari#650). Same shape as the two invitation calls
// above and for the same reason: nothing here is gated on a session or the
// master key, because a caller completing a signup or opening an emailed link
// holds neither. The gateway answers 400 for a bad token, 429 when the shared
// sign-in limiter fires, and 503 when this deployment cannot send mail, so
// apiFetch's session-bounce never triggers on any of them.
//
// None of them invalidates anything. They write to an identity this
// unauthenticated caller cannot read back, and the cache they would touch
// belongs to a session that does not exist yet.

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

// The organization's own upstream provider credentials (#670), which every
// workspace under it inherits. A different table from `/hosted-providers`:
// that one belongs to the process, this one belongs to the tenant.
//
// Archived keys are fetched too, and filtered in the page rather than by a
// second query: archiving is reversible, the list is small, and a toggle that
// refetched would make "show archived" a network round trip for a set the
// browser already holds.
//
// The list itself is organization owner/admin-gated, not member-readable
// (otari-ai#1944), so a caller reachable by a plain member passes `enabled`
// false for them rather than rendering the refusal.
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
