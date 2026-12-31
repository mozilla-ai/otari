import { useMemo, useState } from "react"
import {
  FiAnchor,
  FiCheckCircle,
  FiKey,
  FiShield,
  FiSlash,
  FiUserX,
} from "react-icons/fi"

import type { DeploymentUser } from "@/client"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import {
  PAGE_SIZE_OPTIONS,
  TablePagination,
} from "@/design-system/data/TablePagination"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { SearchField } from "@/design-system/forms/SearchField"
import { Dot } from "@/design-system/indicators/Dot"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { Section } from "@/design-system/layout/Section"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { Toolbar } from "@/design-system/layout/Toolbar"
import {
  useDeploymentAdminAccess,
  useDeploymentUsers,
  useIsBootstrapOperator,
  useUpdateDeploymentUser,
} from "@/shared/api/deployment"
import { formatRelative } from "@/shared/helpers/format"
import { useUrlState } from "@/shared/helpers/urlState"
import { useDebounced } from "@/shared/hooks/useDebounced"
import { useToast } from "@/shared/hooks/useToast"

import {
  accountLabel,
  accountLockoutReason,
  bootstrapHandoverBlockedReason,
  organizationSummary,
  passwordLinkBlockedReason,
} from "./accounts"
import { BlockedEmailsSection } from "./BlockedEmailsSection"
import { BootstrapHandoverDialog } from "./BootstrapHandoverDialog"
import { PasswordLinkDialog } from "./PasswordLinkDialog"

// Every account on the deployment, which is the one identity list that is not
// scoped to an organization. The workspace roster and Members & roles both read
// through a membership and so cannot show an account whose memberships are all
// suspended, which is exactly the account an operator comes looking for; before
// this page the recourse was SQL.
//
// The controls match what the API serves: deactivate (which also ends that
// account's dashboard sessions), reactivate, grant or remove operator access,
// send a password link to someone who cannot sign in, hand the bootstrap
// operator role to another operator (offered to the bootstrap operator alone,
// the one account the gateway lets do it), and keep the email blocklist
// (`BlockedEmailsSection`). Creating an account
// is not here, because an account without a
// membership can do nothing and memberships are the organization surface's; nor
// is deleting one, because historical attribution resolves through rows that
// hang off it.

const URL_DEFAULTS = { q: "", page: "0", size: String(PAGE_SIZE_OPTIONS[0]) }

// The route's `max_length` on `search`: a longer term from a hand-edited URL
// would be refused with a 422 rather than searched.
const MAX_SEARCH_LENGTH = 200

/**
 * The access mark, affirmative: an account that reaches more than the ordinary
 * carries the accent, and one that does not carries the quiet dot rather than a
 * second kind of badge. Member is the unmarked state and reads as one.
 */
function AccessMark({ account }: { account: DeploymentUser }) {
  const { dot, ink, word } = account.is_bootstrap_operator
    ? { dot: "bg-accent", ink: "text-muted", word: "Bootstrap operator" }
    : account.is_superuser
      ? { dot: "bg-accent", ink: "text-muted", word: "Operator" }
      : { dot: "bg-text-subtle", ink: "text-subtle", word: "Member" }
  return (
    <span className={`flex items-center gap-2 text-mono-caption ${ink}`}>
      <Dot className={dot} />
      {word.toUpperCase()}
    </span>
  )
}

export function DeploymentAccountsPage() {
  const access = useDeploymentAdminAccess()
  // Withheld until the gate answers: fetching the list first would put a 404 in
  // the console on every non-operator load to learn what `access` is about to
  // say, and the query would be discarded either way.
  const isGranted = access.data === true
  const url = useUrlState(URL_DEFAULTS)
  // Clamped, because the URL is editable and the route refuses a negative
  // `skip` or a `limit` of zero.
  const page = Math.max(0, url.getNumber("page"))
  const pageSize =
    PAGE_SIZE_OPTIONS.find((size) => size === url.getNumber("size")) ??
    PAGE_SIZE_OPTIONS[0]
  const search = useDebounced(url.get("q").trim().slice(0, MAX_SEARCH_LENGTH))
  const accounts = useDeploymentUsers({ page, pageSize, search }, isGranted)
  const update = useUpdateDeploymentUser()
  const toast = useToast()
  const isBootstrapOperator = useIsBootstrapOperator().data === true
  const [deactivating, setDeactivating] = useState<DeploymentUser>()
  const [handingTo, setHandingTo] = useState<DeploymentUser>()
  const [linkFor, setLinkFor] = useState<DeploymentUser>()

  const rows = accounts.data?.data ?? []

  const columns = useMemo<DataTableColumn<DeploymentUser>[]>(
    () => [
      {
        id: "account",
        header: "Account",
        isRowHeader: true,
        cell: (account) => (
          <div className="flex flex-col gap-0.5">
            <span className="text-body">{accountLabel(account)}</span>
            {/* `full_name?.trim()`, matching `accountLabel`: a name that is
                only whitespace falls back to the email up there, so testing the
                untrimmed value here would print the same address twice. */}
            {account.full_name?.trim() && account.email ? (
              <span
                className="truncate text-xs text-muted"
                title={account.email}
              >
                {account.email}
              </span>
            ) : null}
          </div>
        ),
      },
      {
        id: "organizations",
        header: "Organizations",
        cell: (account) => (
          <span className="text-sm text-muted">
            {organizationSummary(account)}
          </span>
        ),
      },
      {
        id: "last-sign-in",
        header: "Last sign-in",
        // "never" rather than a dash: the column records dashboard sign-ins, and
        // an account that has never had one is a finding rather than missing
        // data. It stays "never" after the sessions expire, which is why the
        // gateway stores the stamp instead of deriving it from live sessions.
        cell: (account) => (
          <span className="text-sm text-muted">
            {formatRelative(account.last_sign_in_at)}
          </span>
        ),
      },
      {
        id: "status",
        header: "Status",
        // A deactivated account takes the danger dot with muted words: its
        // sessions are ended and it cannot sign in, which is worth noticing,
        // and it is also a state an operator chose rather than a fault.
        cell: (account) => (
          <span className="flex items-center gap-2 text-mono-caption text-muted">
            <Dot className={account.is_active ? "bg-success" : "bg-danger"} />
            {account.is_active ? "ACTIVE" : "DEACTIVATED"}
          </span>
        ),
      },
      {
        id: "access",
        header: "Access",
        cell: (account) => <AccessMark account={account} />,
      },
      {
        id: "actions",
        header: "Actions",
        align: "end",
        cell: (account) => {
          const blocked = accountLockoutReason(account)
          const linkBlocked = passwordLinkBlockedReason(account)
          const handoverBlocked = bootstrapHandoverBlockedReason(account)
          return (
            <RowActionRow>
              {isBootstrapOperator ? (
                <RowAction
                  icon={FiAnchor}
                  label="Make bootstrap operator"
                  isDisabled={handoverBlocked !== undefined}
                  ariaLabel={`Make ${accountLabel(account)} the bootstrap operator${handoverBlocked ? ` (${handoverBlocked})` : ""}`}
                  onPress={() => setHandingTo(account)}
                />
              ) : null}
              <RowAction
                icon={FiKey}
                label="Password link…"
                isDisabled={linkBlocked !== undefined}
                ariaLabel={`Send ${accountLabel(account)} a password link${linkBlocked ? ` (${linkBlocked})` : ""}`}
                onPress={() => setLinkFor(account)}
              />
              {/* The reason is folded into each control's own name, as the
                  organization roster does it: a disabled control is not
                  focusable, so an `aria-describedby` would never be announced
                  and the name is the only channel left. `RowAction` repeats that
                  name on a native `title` while the action is refused, which is
                  what reaches a mouse, so neither of these needs a wrapper of
                  its own for it any more. */}
              <RowAction
                // An X for taking something away, a strike for turning
                // something off, which is the split the pair below follows
                // too: the shield is the grant, and a shield with a strike
                // through it said "suspended" where this means "removed".
                icon={account.is_superuser ? FiUserX : FiShield}
                label={
                  account.is_superuser ? "Remove operator" : "Make operator"
                }
                isDestructive={account.is_superuser}
                isDisabled={
                  (account.is_superuser && blocked !== undefined) ||
                  update.isPending
                }
                ariaLabel={
                  account.is_superuser
                    ? `Remove operator access from ${accountLabel(account)}${blocked ? ` (${blocked})` : ""}`
                    : `Grant operator access to ${accountLabel(account)}`
                }
                onPress={() => {
                  const { id } = account
                  if (account.is_superuser) {
                    const label = accountLabel(account)
                    // The call's own promise: a toast's Undo would otherwise
                    // take over the `onSuccess` of a call still in flight.
                    update
                      .mutateAsync({ id, body: { is_superuser: false } })
                      .then(() =>
                        toast.show({
                          title: "Operator access removed",
                          description: label,
                          actionLabel: "Undo",
                          onAction: () =>
                            update.mutate({
                              id,
                              body: { is_superuser: true },
                            }),
                        }),
                      )
                      .catch(() => {})
                    return
                  }
                  update.mutate({ id, body: { is_superuser: true } })
                }}
              />
              <RowAction
                // The same strike the roster's Block wears, because it is
                // the same act: this person's access stops, their record
                // stays.
                icon={account.is_active ? FiSlash : FiCheckCircle}
                label={account.is_active ? "Deactivate…" : "Reactivate"}
                isDestructive={account.is_active}
                isDisabled={
                  (account.is_active && blocked !== undefined) ||
                  update.isPending
                }
                ariaLabel={
                  account.is_active
                    ? `Deactivate ${accountLabel(account)}${blocked ? ` (${blocked})` : ""}`
                    : `Reactivate ${accountLabel(account)}`
                }
                onPress={() => {
                  if (account.is_active) {
                    update.reset()
                    setDeactivating(account)
                    return
                  }
                  update.mutate({
                    id: account.id,
                    body: { is_active: true },
                  })
                }}
              />
            </RowActionRow>
          )
        },
      },
    ],
    [update, toast, isBootstrapOperator],
  )

  if (access.isLoading) {
    return <PageLoading label="Loading accounts…" />
  }

  // A gate that failed to answer is not a gate that said no, so a failed request
  // is reported as one rather than falling into the refusal below, which would
  // tell an operator the page is not theirs because asking for it 500ed. Every
  // status reads that way, a 404 included: whether this deployment serves the
  // surface at all is the `surface` axis, settled before the shell routed here,
  // so inferring it from a status code would be a second answer to a question
  // the registry already answers.
  if (access.isError) {
    return (
      <PageStack>
        <PageIntro title="Accounts" />
        <ErrorBanner error={access.error} />
      </PageStack>
    )
  }

  // The API refuses a non-operator with 404 rather than 403, so a caller who is
  // not one lands here rather than being signed out. The sidebar drops the row
  // on the same answer, which makes this the state of somebody who arrived by
  // URL or whose access was taken away while the page was open.
  if (!isGranted) {
    return (
      <PageStack>
        <PageIntro title="Accounts" />
        <EmptyState
          title="Accounts is not available to you"
          description="Managing the deployment's accounts is for its operators. Ask one of them if you need access here."
        />
      </PageStack>
    )
  }

  return (
    <PageStack>
      <PageIntro title="Accounts" />

      <ErrorBanner error={accounts.error ?? update.error} />

      <InfoBanner>
        Your own account, and the bootstrap operator that master-key sign-in
        reaches this deployment through, cannot be deactivated or lose operator
        access here. Everything else on this page applies to them normally. The
        bootstrap operator can hand that role to another operator.
      </InfoBanner>

      <Section>
        <Toolbar>
          <SearchField
            label="Search accounts"
            placeholder="Search by name or email"
            value={url.get("q")}
            onChange={(value) => url.patch({ q: value, page: 0 })}
            className="md:w-80"
          />
        </Toolbar>

        <TableScrollFrame className="otari-accounts-table">
          <DataTable
            mobileLayout="cards"
            ariaLabel="Deployment accounts"
            columns={columns}
            rows={rows}
            getRowKey={(account) => account.id}
            isLoading={accounts.isLoading}
            // The caller's own account is always listed, until a search.
            loadingRows={search ? undefined : 1}
            emptyContent={
              search ? "No accounts match this search." : "No accounts yet."
            }
          />
        </TableScrollFrame>
        <TablePagination
          page={page}
          pageSize={pageSize}
          total={accounts.data?.count ?? null}
          rowsOnPage={rows.length}
          onPageChange={(next) => url.patch({ page: next })}
          onPageSizeChange={(size) => url.patch({ size, page: 0 })}
          isFetching={accounts.isFetching}
          label="accounts"
        />
      </Section>

      <BlockedEmailsSection />

      <ConfirmDialog
        isOpen={deactivating !== undefined}
        onOpenChange={(open) => {
          if (!open) setDeactivating(undefined)
        }}
        heading="Deactivate account"
        body={
          <>
            Deactivate{" "}
            <strong>{deactivating ? accountLabel(deactivating) : ""}</strong>?
            Their dashboard sessions end straight away and they cannot sign in
            again until the account is reactivated. Their memberships and usage
            history are left exactly as they are. This closes the dashboard and
            not the API: any key they created belongs to its workspace and goes
            on working until it is revoked on Keys.
          </>
        }
        confirmLabel="Deactivate account"
        isPending={update.isPending}
        error={update.error}
        onConfirm={() => {
          if (deactivating) {
            const { id } = deactivating
            const label = accountLabel(deactivating)
            update
              .mutateAsync({ id, body: { is_active: false } })
              .then(() => {
                setDeactivating(undefined)
                toast.show({
                  title: "Account deactivated",
                  description: label,
                  actionLabel: "Undo",
                  onAction: () =>
                    update.mutate({ id, body: { is_active: true } }),
                })
              })
              .catch(() => {})
          }
        }}
      />

      {handingTo ? (
        <BootstrapHandoverDialog
          key={handingTo.id}
          account={handingTo}
          onClose={() => setHandingTo(undefined)}
        />
      ) : null}

      <PasswordLinkDialog
        account={linkFor}
        onClose={() => setLinkFor(undefined)}
      />
    </PageStack>
  )
}
