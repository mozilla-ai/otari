import { Button } from "@heroui/react"
import { useNavigate } from "@tanstack/react-router"
import { useMemo, useState } from "react"
import {
  FiCheckCircle,
  FiDollarSign,
  FiEdit2,
  FiLayers,
  FiSend,
  FiSlash,
  FiUserMinus,
  FiUserPlus,
  FiXCircle,
} from "react-icons/fi"

import type {
  BulkInviteOrganizationMembersResult,
  InviteOrganizationMemberRequest,
  InviteOrganizationMemberResult,
  MemberAttribution,
  MemberCeiling,
  MembershipRole,
  OrganizationContext,
  OrganizationMember,
  Workspace,
  WorkspaceAssignment,
  WorkspaceBudgetDefault,
  WorkspaceMemberRole,
} from "@/client"
import { CopyableValue } from "@/design-system/actions/CopyField"
import { RowMenu, RowMenuPlaceholder } from "@/design-system/actions/RowMenu"
import {
  CellPlaceholder,
  DataTable,
  type DataTableColumn,
} from "@/design-system/data/DataTable"
import { TablePagination } from "@/design-system/data/TablePagination"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { Select } from "@/design-system/forms/Select"
import { TextArea } from "@/design-system/forms/TextArea"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import { Dot } from "@/design-system/indicators/Dot"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { Disclosure } from "@/design-system/navigation/Disclosure"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import {
  budgetLabeler,
  type LabelableBudget,
} from "@/features/budgets/budgetLabel"
import {
  accessLabel,
  ModelScopeControl,
} from "@/features/models/ModelScopeControl"
import { limitDialogCopy } from "@/features/spend/limitCopy"
import {
  type LimitTarget,
  limitLine,
  limitsOnPerson,
} from "@/features/spend/limits"
import { SetLimitDialog } from "@/features/spend/SetLimitDialog"
import { ToolScopeControl } from "@/features/tools/ToolScopeControl"
import {
  useAllSpendCeilings,
  useBudgets,
  useMemberCeilingWriter,
  useOrganizationBudgets,
  useRefreshSpendCeilings,
} from "@/shared/api/budgets"
import type { EndedReason } from "@/shared/api/organizations"
import {
  useBulkInviteOrganizationMembers,
  useDeploymentOperator,
  useInviteOrganizationMember,
  useOrganizationContext,
  useOrganizationMembersPage,
  useReissueOrganizationMemberInvitation,
  useRemoveOrganizationMember,
  useRestoreOrganizationMember,
  useRevokeOrganizationMemberInvitation,
  useUpdateOrganizationMember,
} from "@/shared/api/organizations"
import { useUpdateUser } from "@/shared/api/users"
import {
  useAddWorkspaceMember,
  useAllWorkspaceBudgetDefaults,
  useRemoveWorkspaceMember,
  useUpdateWorkspaceMemberRole,
  useWorkspaces,
} from "@/shared/api/workspaces"
import { parseAddresses } from "@/shared/helpers/addresses"
import { mailDelivers } from "@/shared/helpers/bootstrap"
import { absoluteDashboardLink } from "@/shared/helpers/dashboardLink"
import { formatDateTime, formatUsd } from "@/shared/helpers/format"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDeployment } from "@/shared/hooks/useDeployment"
import { useHeldDialogTarget } from "@/shared/hooks/useHeldDialogTarget"
import { useToast } from "@/shared/hooks/useToast"
import { attributionId } from "./attribution"
import { demotionWarnings } from "./demotion"
import {
  MemberIdentityCell,
  MemberIdentityPlaceholder,
} from "./MemberIdentityCell"
import {
  asMembershipRole,
  canManage,
  ENDED_REASONS,
  grantableRoleOptions,
  isDemotionFromManager,
  isManagementRole,
  isPromotionToManager,
  listNames,
  MEMBERSHIP_ROLE_OPTIONS,
  memberLabel,
  memberRowKey,
  membershipChangeBlockedReason,
  membershipLabel,
  restoreBlockedReason,
} from "./roles"

// An organization role grants no deployment authority; that is set from
// Platform Admin.

const DEFAULT_PAGE_SIZE = 25

/** One workspace a person is in, with the ceiling they hold there. */
interface WorkspacePlacement {
  workspaceId: string
  workspaceName: string
  // The `workspace_member` row's id. Carried explicitly rather than read back
  // off the ceiling: a ceiling names a membership, so deriving the membership
  // from the ceiling is null exactly when there is no ceiling yet, which is the
  // case where one is about to be created.
  membershipId: string
  role: string
  // Widened rather than emptied: a ceiling is an object, so it has no empty
  // value that does not read as a real one. The wire spells absent `null` and
  // the mapping below converts it.
  ceiling?: MemberCeiling
}

// Columns reading the gateway identity behind a membership rather than the
// membership itself, withheld from non-operators. "access" renders under the
// member's name rather than as its own column, and stays listed here so both
// operator-gated surfaces remain easy to find together.
const DEPLOYMENT_WIDE_COLUMNS = new Set(["access", "spend"])

// One tab per way a membership ends, so a reason added to the wire gets its tab from
// `ENDED_REASONS` rather than from an edit here. The cast restores the key type that
// `Object.entries` widens to `string`.
const endedReasonTabs = Object.entries(ENDED_REASONS) as [
  EndedReason,
  (typeof ENDED_REASONS)[EndedReason],
][]

// Offered in the menu of a current membership and of one that has ended, because a
// membership that grants nothing now still has the history it ran up while it did.
function sessionsAction(
  member: OrganizationMember,
  navigate: ReturnType<typeof useNavigate>,
) {
  return {
    id: "sessions",
    label: "See their sessions",
    hint: "Everything their agents ran, in Traces",
    icon: FiLayers,
    run: () =>
      void navigate({
        to: "/traces",
        search: { range: "30d", user_id: attributionId(member) ?? undefined },
      }),
  }
}

/**
 * The frozen dot-and-word: a square mark, an uppercase word in mono, and ink
 * that says how much to care. No chip, because a chip is a box and this page
 * has none left.
 *
 * The severity rule the rest of the surface follows: a danger dot with muted
 * words means "worth noticing", a danger dot with danger words means "this is
 * refusing requests right now". Suspended is the first, blocked is the second.
 */
function StatusMark({
  status,
  reason,
}: {
  status: string
  reason?: EndedReason
}) {
  // What ended a membership is what names it. All three ways end as the same
  // status, so the status word would contradict the sentence on the row. Danger
  // is for a removal alone, because nobody did wrong by declining an invitation
  // or by having one withdrawn.
  const { dot, ink, word } = reason
    ? {
        dot: reason === "removed_by_admin" ? "bg-danger" : "bg-text-subtle",
        ink: reason === "removed_by_admin" ? "text-muted" : "text-subtle",
        word: ENDED_REASONS[reason].label,
      }
    : // Not a membership status: it is the gateway refusing this person's keys,
      // and it is shown here because the membership is active while every
      // request fails.
      status === "blocked"
      ? { dot: "bg-danger", ink: "text-danger", word: "Blocked" }
      : status === "active"
        ? { dot: "bg-success", ink: "text-muted", word: "Active" }
        : status === "suspended"
          ? {
              dot: "bg-danger",
              ink: "text-muted",
              word: membershipLabel(status),
            }
          : status === "expired"
            ? { dot: "bg-warning", ink: "text-muted", word: "Invite expired" }
            : {
                dot: "bg-text-subtle",
                ink: "text-subtle",
                word: membershipLabel(status),
              }
  return (
    <span className={`flex items-center gap-2 text-mono-caption ${ink}`}>
      <Dot className={dot} />
      {word.toUpperCase()}
    </span>
  )
}

// An invited row whose link has passed its expiry, whether or not anyone opened it.
function invitationExpired(member: OrganizationMember): boolean {
  return (
    member.status === "invited" &&
    Boolean(member.invitation_expires_at) &&
    new Date(member.invitation_expires_at ?? "").getTime() <= Date.now()
  )
}

// After an invite or a reissue: whether it was emailed, and the link to share
// when it was not. A delivered link goes to the invitee's mailbox alone. Where
// signup is open, only an operator gets an unsent link back; anyone else's
// invitee accepts from their pending invitations once signed in.
function InvitationLinkDialog({
  result,
  isOpen,
  onClose,
  title,
}: {
  result: InviteOrganizationMemberResult
  isOpen: boolean
  onClose: () => void
  title: string
}) {
  const acceptLink = result.accept_link
    ? absoluteDashboardLink(result.accept_link)
    : null
  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title={title}
      // Dismissable unless this is the only place the link is shown, in which
      // case the acknowledgement is the way out rather than one of two.
      isDismissable={!acceptLink}
      submitLabel="Done"
      hideCancel
      onSubmit={onClose}
      isPending={false}
    >
      <InfoBanner>
        {result.mail_sent ? (
          <>
            An email with an accept link was sent to{" "}
            <strong>{result.email}</strong>.
          </>
        ) : !acceptLink ? (
          <>
            {result.mail_limited
              ? "Otari held the email back: this organization or this address has had its share of invitation emails for today. "
              : "Otari did not send the email. "}
            <strong>{result.email}</strong> will find the invitation once they
            sign in with that address.
          </>
        ) : result.mail_limited ? (
          <>
            Otari held the email back: this organization or this address has had
            its share of invitation emails for today. Share this link with{" "}
            <strong>{result.email}</strong> yourself.
          </>
        ) : (
          // Not "mail isn't configured": mail_sent is also false when a
          // configured transport's send failed, and that copy would send an
          // operator to debug a configuration that may be fine.
          <>
            Otari did not send the email. Share this link with{" "}
            <strong>{result.email}</strong> yourself.
          </>
        )}
      </InfoBanner>
      {acceptLink ? (
        <>
          <CopyableValue value={acceptLink} label="Accept link">
            <span className="break-all text-xs">{acceptLink}</span>
          </CopyableValue>
          <p className="text-xs text-muted">
            Whoever opens it can join as {result.email}, and may choose its
            first password, so send it only to them. It works once, until{" "}
            {formatDateTime(result.expires_at)}. Lost it? Reissue the invitation
            from the members list for a new one.
          </p>
        </>
      ) : null}
    </FormDialog>
  )
}

// Adding someone is an address plus a role, and optionally the workspaces to
// drop them into once they accept. The membership lands `invited`. The accept
// link is emailed where mail can be sent, and comes back to share only when
// the email did not go out: the only way in on a deployment without mail,
// since claiming an identity through signup needs mail and accepting with a
// password does not. Where signup is open the link comes back to an operator
// alone, which the bootstrap cannot say, so InvitationLinkDialog reads the
// response rather than this form guessing.
function InviteMemberForm({
  isOpen,
  onClose,
}: {
  isOpen: boolean
  onClose: () => void
}) {
  const invite = useInviteOrganizationMember()
  const bulkInvite = useBulkInviteOrganizationMembers()
  const { mail } = useDeployment()
  const workspaces = useWorkspaces()
  const { selected } = useSelectedWorkspace()
  const [email, setEmail] = useState("")
  const [role, setRole] = useState<MembershipRole>("member")
  const [workspaceIds, setWorkspaceIds] = useState<string[]>([])
  // The roles this caller may give, by name alone: the table beside it says
  // what each one does.
  const roleOptions = grantableRoleOptions(
    useOrganizationContext().data?.role,
  ).map(({ value, label }) => ({ value, label }))
  const [result, setResult] = useState<InviteOrganizationMemberResult>()
  const [outcomes, setOutcomes] =
    useState<BulkInviteOrganizationMembersResult>()
  const addresses = parseAddresses(email)

  // Seeded once the workspace list answers, and only then: the default is a
  // starting point the operator can clear, not a value re-imposed on every
  // render.
  const rows = workspaces.data
  const [seeded, setSeeded] = useState(false)
  // Everything the operator can change, against what the form was seeded with.
  const { isDirty, reset: reseed } = useDirtySnapshot({
    email,
    role,
    workspaceIds,
  })
  if (!seeded && rows && rows.length > 0) {
    setSeeded(true)
    // The workspace the shell is on, when it is one of this organization's.
    // Otherwise the first, which is the default workspace on a deployment that
    // has not made others.
    const preferred = rows.find(
      (workspace) => workspace.id === selected?.workspace_id,
    )
    const defaults = [(preferred ?? rows[0]).id]
    setWorkspaceIds(defaults)
    // Part of the seed, not a change: this lands after mount, so a snapshot
    // taken at first render would report the form dirty the moment the roster
    // answers, and Escape would ask before closing an untouched form.
    //
    // The mount values, not `email` and `role` as they stand: the roster pages
    // through `fetchAllPaged`, so on a cold cache this can fire after the
    // operator has typed an address, and seeding what they typed would make the
    // guard forget it.
    reseed({ email: "", role: "member", workspaceIds: defaults })
  }

  const toggleWorkspace = (id: string, checked: boolean) =>
    setWorkspaceIds((current) =>
      checked ? [...current, id] : current.filter((one) => one !== id),
    )

  const submit = () => {
    const body: Omit<InviteOrganizationMemberRequest, "email"> = {
      role,
      // Omitted rather than sent empty: no assignment is not the same request
      // as an empty list of them.
      workspace_assignments:
        workspaceIds.length > 0
          ? workspaceIds.map(
              (workspace_id): WorkspaceAssignment => ({
                workspace_id,
                // A viewer of the organization is a viewer of its workspaces.
                role: role === "viewer" ? "viewer" : "member",
              }),
            )
          : null,
    }
    if (addresses.length === 1) {
      invite.mutate({ ...body, email: addresses[0] }, { onSuccess: setResult })
      return
    }
    bulkInvite.mutate(
      { ...body, emails: addresses },
      { onSuccess: setOutcomes },
    )
  }

  if (outcomes) {
    const { invited, failed } = outcomes
    const unsent = invited.filter((one) => !one.mail_sent).length
    const toShare = invited.filter(
      (one) => !one.mail_sent && one.accept_link,
    ).length
    const limited = invited.some((one) => one.mail_limited)
    return (
      <FormDialog
        isOpen={isOpen}
        onOpenChange={(open) => {
          if (!open) onClose()
        }}
        title="Invitations"
        // Same rule as the single result: a link that was not emailed is shown
        // only here, so the acknowledgement is the way out.
        isDismissable={toShare === 0}
        submitLabel="Done"
        hideCancel
        onSubmit={onClose}
        isPending={false}
      >
        <InfoBanner>
          Invited {invited.length} of {invited.length + failed.length}.
          {unsent > 0
            ? ` Otari did not send ${unsent === 1 ? "one email" : `${unsent} emails`}; ${toShare > 0 ? "share those links yourself." : "those people find the invitation once they sign in."}`
            : null}
          {limited
            ? " Some were held back because this organization or an address has had its share of invitation emails for today."
            : null}
        </InfoBanner>
        <ul className="flex flex-col gap-3">
          {failed.map((one) => (
            <li key={one.email} className="flex flex-col gap-1">
              <strong className="break-all text-sm">{one.email}</strong>
              <span className="text-xs text-danger">{one.detail}</span>
            </li>
          ))}
          {invited.map((one) => (
            <li key={one.invitation_id} className="flex flex-col gap-1">
              <strong className="break-all text-sm">{one.email}</strong>
              {one.mail_sent ? (
                <span className="text-xs text-muted">Email sent.</span>
              ) : !one.accept_link ? (
                <span className="text-xs text-muted">
                  Not emailed. They find the invitation once they sign in.
                </span>
              ) : (
                <CopyableValue
                  value={absoluteDashboardLink(one.accept_link)}
                  label={`Accept link for ${one.email}`}
                >
                  <span className="break-all text-xs">
                    {absoluteDashboardLink(one.accept_link)}
                  </span>
                </CopyableValue>
              )}
            </li>
          ))}
        </ul>
      </FormDialog>
    )
  }

  if (result) {
    return (
      <InvitationLinkDialog
        result={result}
        isOpen={isOpen}
        onClose={onClose}
        title="Invitation"
      />
    )
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title="Invite member"
      submitLabel={
        addresses.length > 1
          ? `Invite ${addresses.length} members`
          : "Invite member"
      }
      onSubmit={submit}
      isPending={invite.isPending || bulkInvite.isPending}
      isSubmitDisabled={addresses.length === 0}
      isDirty={isDirty}
      error={invite.error ?? bulkInvite.error}
    >
      <div className="grid gap-4 sm:grid-cols-2">
        <TextArea
          label="Email addresses"
          value={email}
          onChange={setEmail}
          placeholder="alice@example.com, bob@example.com"
          rows={2}
          isRequired
          className="sm:col-span-2"
          description={
            mailDelivers(mail)
              ? "One or more, separated by commas or new lines. An email with an accept link is sent here. The membership becomes active once they follow it."
              : "One or more, separated by commas or new lines. Nothing this deployment emails reaches an inbox, so the result shows how they join: an accept link to share, or accepting once they sign in with this address."
          }
        />
        <Select
          label="Organization role"
          value={role}
          onChange={(value) => setRole(asMembershipRole(value) ?? "member")}
          options={roleOptions}
          shouldReserveMessage={false}
        />
      </div>
      {workspaces.data && workspaces.data.length > 0 ? (
        <fieldset className="flex flex-col gap-2">
          <legend className="text-body">Workspaces (optional)</legend>
          <span className="text-xs text-muted">
            Granted once the invitation is accepted, not before.
          </span>
          {isManagementRole(role) ? (
            <span className="text-caption">
              They will be a member of every workspace. Selecting one gives them
              its default limit, if it has one.
            </span>
          ) : workspaceIds.length === 0 ? (
            <span className="text-caption text-warning">
              With none selected they join the organization but no workspace,
              and will see nothing until someone assigns them one.
            </span>
          ) : null}
          {workspaces.data.map((workspace) => (
            <Checkbox
              key={workspace.id}
              isSelected={workspaceIds.includes(workspace.id)}
              onChange={(isSelected) =>
                toggleWorkspace(workspace.id, isSelected)
              }
            >
              {workspace.name}
            </Checkbox>
          ))}
        </fieldset>
      ) : null}
    </FormDialog>
  )
}

/**
 * Everything about one person that is not their organization role.
 *
 * One editor rather than a control per column: what their keys may call, which
 * workspaces they are in, and what they may spend in each are the same
 * question asked three ways, and editing them separately meant three round
 * trips through the same row.
 *
 * The three live in different tables, so a save is several writes rather than
 * one. They are ordered: memberships first, then ceilings, because a ceiling is
 * keyed on the *membership* and a workspace someone has just been added to has
 * no membership id until the server answers. The ceilings are refetched
 * between the two passes for the same reason, since joining a workspace with a
 * default budget materializes a ceiling server-side that this form then has to
 * edit rather than duplicate.
 *
 * Ceilings go through the deployment's surface for an operator and the
 * organization's for anyone else who may edit, so an organization's owners and
 * admins cap their members here with the organization's own budgets.
 */
function MemberEditor({
  isOpen,
  member,
  spendRow,
  workspaces,
  budgets,
  defaultByWorkspace,
  defaultsLoaded,
  budgetsKnown,
  placements,
  isOperator,
  onClose,
}: {
  isOpen: boolean
  member: OrganizationMember
  spendRow: MemberAttribution | undefined
  workspaces: Workspace[]
  // The deployment's budgets for an operator, the organization's otherwise.
  budgets: LabelableBudget[]
  // What each workspace hands a new member, used both to say what someone would
  // get and to give a ceiling created here the same cadence.
  defaultByWorkspace: ReadonlyMap<string, WorkspaceBudgetDefault>
  // The workspaces whose default has been read, so a row with none shows a
  // real "No ceiling" rather than one still on its way.
  defaultsLoaded: readonly string[]
  budgetsKnown: boolean
  placements: WorkspacePlacement[]
  /**
   * Model access writes the deployment-wide `users` row, so it is operator-only.
   */
  isOperator: boolean
  onClose: () => void
}) {
  const updateUser = useUpdateUser()
  const addMember = useAddWorkspaceMember()
  const removeMember = useRemoveWorkspaceMember()
  const updateRole = useUpdateWorkspaceMemberRole()
  const ceilingWriter = useMemberCeilingWriter(
    isOperator ? "deployment" : "organization",
  )
  // A join that keeps the workspace's default writes no ceiling, so nothing
  // else would refresh the spend ceilings the row menu reads.
  const refreshRoster = useRefreshSpendCeilings()

  const initial = useMemo(() => {
    const byWorkspace = new Map(
      placements.map((placement) => [placement.workspaceId, placement]),
    )
    return new Map(
      workspaces.map((workspace) => {
        const placement = byWorkspace.get(workspace.id)
        return [
          workspace.id,
          {
            member: Boolean(placement),
            role: placement?.role ?? "member",
            // A budget, not a figure. Nothing outside the budgets page maps a
            // cap to an amount, so the period comes with it and there is no
            // cadence to reconcile here. Undefined until picked on a workspace
            // they are not in yet, where the row shows the workspace's default.
            budgetId: placement
              ? (placement.ceiling?.budget_id ?? "")
              : (undefined as string | undefined),
          },
        ]
      }),
    )
  }, [workspaces, placements])

  const [rows, setRows] = useState(initial)
  const [allowedModels, setAllowedModels] = useState<string[] | undefined>(
    spendRow?.allowed_models ?? undefined,
  )
  const [allowedTools, setAllowedTools] = useState<string[] | undefined>(
    spendRow?.allowed_tools ?? undefined,
  )
  const [scopeValid, setScopeValid] = useState(true)
  const [toolScopeValid, setToolScopeValid] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<unknown>(undefined)

  // "No ceiling" first, then every budget. A workspace's own default is labelled
  // so an admin can tell the inherited one from the rest without leaving the
  // form to look it up.
  const nameBudget = budgetLabeler(budgets)
  // The operator's list carries the deployment's budgets beside the active
  // organization's, and which one a ceiling names decides who can move it: the
  // deployment's is nobody's to edit from a tenant. Marked only when the list
  // holds both, so a single-tenant deployment's picker gains no noise.
  const markDeployment = budgets.some(
    (budget) => typeof budget.organization_id === "string",
  )
  const budgetOptions = (
    fallback: WorkspaceBudgetDefault | undefined,
    current: string,
  ) => [
    { value: "", label: "No ceiling" },
    // A budget this list does not hold is kept as an option, so the picker
    // shows it rather than a blank, and picking another budget moves it: the
    // workspace's default while the list loads, or a ceiling set at the
    // deployment level, seen from the organization's surface.
    ...(current === "" || budgets.some((budget) => budget.budget_id === current)
      ? []
      : current === fallback?.budget_id
        ? [
            {
              value: current,
              label: `${fallback.name ?? "Unnamed budget"} (workspace default)`,
            },
          ]
        : isOperator
          ? []
          : [{ value: current, label: "Set by the deployment" }]),
    ...budgets.map((budget) => {
      const named = nameBudget(budget)
      const label =
        markDeployment && budget.organization_id == null
          ? `${named} (deployment)`
          : named
      return {
        value: budget.budget_id,
        label:
          budget.budget_id === fallback?.budget_id
            ? `${label} (workspace default)`
            : label,
      }
    }),
  ]

  const setRow = (
    id: string,
    patch: Partial<{ member: boolean; role: string; budgetId: string }>,
  ) =>
    setRows((current) => {
      const next = new Map(current)
      const existing = next.get(id)
      if (existing) next.set(id, { ...existing, ...patch })
      return next
    })

  const canSave = !saving && scopeValid && toolScopeValid
  // A workspace viewer's own keys stop working, and leaving a workspace turns
  // off every key billed to them there for good.
  const keysStopIn = placements.flatMap((placement) =>
    placement.role !== "viewer" &&
    rows.get(placement.workspaceId)?.member &&
    rows.get(placement.workspaceId)?.role === "viewer"
      ? [placement.workspaceName]
      : [],
  )
  const keysOffIn = placements.flatMap((placement) =>
    rows.get(placement.workspaceId)?.member === false
      ? [placement.workspaceName]
      : [],
  )
  // The workspace rows are a Map, which `JSON.stringify` flattens to `{}`, so
  // the guard is handed their entries. Both halves seed on mount and neither
  // changes on its own, so nothing here arms without a keystroke.
  const { isDirty } = useDirtySnapshot({
    rows: [...rows],
    allowedModels,
    allowedTools,
    scopeValid,
    toolScopeValid,
  })

  const save = async () => {
    if (!canSave || !member.user_id) return
    setSaving(true)
    setError(undefined)
    try {
      if (spendRow && member.attribution_user_id) {
        await updateUser.mutateAsync({
          id: member.attribution_user_id,
          // `null` is how the wire spells "not restricted".
          body: {
            allowed_models: allowedModels ?? null,
            allowed_tools: allowedTools ?? null,
          },
        })
      }

      // Pass one: memberships. The id of anything created here is kept, since
      // a ceiling names the membership and nothing else can resolve it yet.
      // From the membership row, not from the ceiling: reading it off the
      // ceiling was null for anyone already in a workspace who held no ceiling
      // yet, so the create branch below never ran and the form closed reporting
      // success. That is the ordinary path through this page: the member is
      // already in the workspace and is being given a budget for the first time.
      const membershipIds = new Map<string, string>(
        placements.map((placement) => [
          placement.workspaceId,
          placement.membershipId,
        ]),
      )
      const wasMember = new Set(
        placements.map((placement) => placement.workspaceId),
      )
      const roleWas = new Map(
        placements.map((placement) => [placement.workspaceId, placement.role]),
      )
      for (const [workspaceId, row] of rows) {
        if (row.member && !wasMember.has(workspaceId)) {
          const created = await addMember.mutateAsync({
            workspaceId,
            userId: member.user_id,
            role: row.role as WorkspaceMemberRole,
          })
          membershipIds.set(workspaceId, created.id)
        } else if (!row.member && wasMember.has(workspaceId)) {
          await removeMember.mutateAsync({
            workspaceId,
            userId: member.user_id,
          })
        } else if (row.member && roleWas.get(workspaceId) !== row.role) {
          await updateRole.mutateAsync({
            workspaceId,
            userId: member.user_id,
            role: row.role as WorkspaceMemberRole,
          })
        }
      }

      // Pass two: ceilings, against a roster that now includes the joins above
      // and the ceilings their workspaces' defaults just materialized.
      const ceilings = new Map(
        (await ceilingWriter.fetchAll()).map((ceiling) => [
          ceiling.scope_id,
          ceiling,
        ]),
      )
      for (const [workspaceId, row] of rows) {
        if (!row.member) continue
        // An unpicked row saves what it showed. Joining can give a returning
        // member back an older ceiling, so the default is written over it. With
        // the defaults still loading, what joining gave them stands.
        const shown =
          row.budgetId ??
          defaultByWorkspace.get(workspaceId)?.budget_id ??
          (defaultsLoaded.includes(workspaceId) ? "" : undefined)
        if (shown === undefined) continue
        const membershipId = membershipIds.get(workspaceId)
        if (!membershipId) continue
        const existing = ceilings.get(membershipId)
        // A returning member's ceiling on a budget this caller cannot pick, such
        // as one the deployment set, is not theirs to replace unasked. Until the
        // budgets load, no ceiling can be told apart from one of those.
        if (
          row.budgetId === undefined &&
          existing &&
          !(
            budgetsKnown &&
            budgets.some(({ budget_id }) => budget_id === existing.budget_id)
          )
        ) {
          continue
        }
        const wanted = shown === "" ? null : shown
        if (existing && wanted === null) {
          await ceilingWriter.remove(existing.id)
        } else if (
          existing &&
          wanted !== null &&
          existing.budget_id !== wanted
        ) {
          await ceilingWriter.update({ id: existing.id, budgetId: wanted })
        } else if (!existing && wanted !== null) {
          await ceilingWriter.create({
            scopeId: membershipId,
            budgetId: wanted,
          })
        }
      }
      onClose()
    } catch (caught) {
      setError(caught)
    } finally {
      // Also after a failure: a join may have landed before it.
      refreshRoster()
      setSaving(false)
    }
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      // `lg`: the workspace access table is three columns wide.
      size="lg"
      title="Edit member"
      description={memberLabel(member)}
      submitLabel="Save"
      onSubmit={() => void save()}
      isPending={saving}
      isSubmitDisabled={!scopeValid || !toolScopeValid}
      isDirty={isDirty}
      error={error}
    >
      {/* Withheld entirely from a caller who does not operate the deployment.
          `spendRow` comes from `useUsers(isOperator)`, so for them it is always
          undefined and the fallback below would report "no spend row yet" for a
          row that may well exist. That is the confusion the roster's own
          member cell is gated to avoid: a withheld read must not read as an
          absent gateway identity. */}
      {!isOperator ? null : spendRow ? (
        <>
          <ModelScopeControl
            title="Model access (default for this member’s keys)"
            description="The models this member’s keys may list and call by default. A key can narrow this, but never exceed it."
            initial={spendRow.allowed_models ?? undefined}
            onChange={(value, isValid) => {
              setAllowedModels(value)
              setScopeValid(isValid)
            }}
          />
          <ToolScopeControl
            title="Tool access (default for this member’s keys)"
            description="The search and fetch tools this member’s keys may run on /v1/search and /v1/fetch by default. Left on its default, a key follows its own model access, or the member’s when it has none: unrestricted runs every tool, restricted only a search tool named there as provider:tool (deprecated). A key can narrow this, but never exceed it."
            inheritLabel="Default"
            initial={spendRow.allowed_tools ?? undefined}
            onChange={(value, isValid) => {
              setAllowedTools(value)
              setToolScopeValid(isValid)
            }}
          />
        </>
      ) : (
        <span className="text-xs text-muted">
          No spend row yet, so there is no model access to set. One is minted
          when a key is issued to this member.
        </span>
      )}

      <div className="flex flex-col gap-2">
        <span className="text-body">Workspace access</span>
        {isManagementRole(member.role) ? (
          <span className="text-xs text-muted">
            An organization {member.role} is a member of every workspace and
            manages it, ticked or not. Tick one to limit what they spend there:
            they get its default limit if it has one, or the budget you pick.
          </span>
        ) : null}
        <div className="overflow-x-auto overscroll-x-contain">
          <table className="w-full min-w-lg text-sm">
            <thead>
              <tr className="text-left text-xs text-muted">
                <th scope="col" className="py-1 font-medium">
                  Workspace
                </th>
                <th scope="col" className="py-1 font-medium">
                  Workspace role
                </th>
                <th scope="col" className="py-1 font-medium">
                  Budget
                </th>
              </tr>
            </thead>
            <tbody>
              {workspaces.map((workspace) => {
                const row = rows.get(workspace.id)
                if (!row) return null
                const fallback = defaultByWorkspace.get(workspace.id)
                const budgetId = row.budgetId ?? fallback?.budget_id ?? ""
                return (
                  <tr key={workspace.id} className="border-t border-border">
                    <td className="py-1.5">
                      <Checkbox
                        isSelected={row.member}
                        onChange={(next) =>
                          setRow(workspace.id, { member: next })
                        }
                      >
                        {workspace.name}
                      </Checkbox>
                    </td>
                    <td className="py-1.5">
                      <FilterSelect
                        ariaLabel={`Workspace role in ${workspace.name}`}
                        value={row.role}
                        onChange={(next) =>
                          setRow(workspace.id, { role: next })
                        }
                        options={MEMBERSHIP_ROLE_OPTIONS}
                        disabled={!row.member}
                      />
                    </td>
                    <td className="py-1.5">
                      <FilterSelect
                        ariaLabel={`Budget in ${workspace.name}`}
                        value={budgetId}
                        onChange={(next) =>
                          setRow(workspace.id, { budgetId: next })
                        }
                        options={budgetOptions(fallback, budgetId)}
                        disabled={!row.member}
                      />
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {keysStopIn.length > 0 ? (
          <span className="text-caption">
            The API keys they created for themselves in {listNames(keysStopIn)}{" "}
            stop working. They can turn them back on if they get a higher role
            there again.
          </span>
        ) : null}
        {keysOffIn.length > 0 ? (
          <span className="text-caption">
            Their API keys in {listNames(keysOffIn)} stop working, and stay off
            if they are added back.
          </span>
        ) : null}
        <span className="text-xs text-muted">
          New members get the workspace’s default budget if it has one. Choosing
          a different budget here changes only this person’s allowance in that
          workspace.
        </span>
      </div>
    </FormDialog>
  )
}

const NO_WORKSPACES: string[] = []

export function OrganizationMembersPage() {
  const context = useOrganizationContext()
  const [page, setPage] = useState(0)
  const [pageSize, setPageSize] = useState(DEFAULT_PAGE_SIZE)
  // Which view the table shows: the current memberships, or those that ended for
  // one reason. Each is a query key of its own, so switching back does not refetch.
  // NOTE: The query keeps the previous rows while the new key loads, so a cell can
  // be asked to render a row from another view and must read the row's own status
  // rather than this state.
  const [endedReason, setEndedReason] = useState<EndedReason | "">("")
  const members = useOrganizationMembersPage(page, pageSize, endedReason)
  const update = useUpdateOrganizationMember()
  const remove = useRemoveOrganizationMember()
  const restore = useRestoreOrganizationMember()
  const revoke = useRevokeOrganizationMemberInvitation()
  const reissue = useReissueOrganizationMemberInvitation()
  const toast = useToast()
  const [reissued, setReissued] = useState<InviteOrganizationMemberResult>()

  // `/users`, `/budgets` and `/scoped-budgets` 403 for a tenant. Their columns
  // are hidden, not dashed: a dash here means "no gateway identity yet".
  const { isOperator } = useDeploymentOperator()
  const updateUser = useUpdateUser()

  const [editingMember, setEditingMember] = useState<string>()
  const [removing, setRemoving] = useState<OrganizationMember>()
  // A person's spend limit is set from their row's menu.
  const [limiting, setLimiting] = useState<LimitTarget>()
  const navigate = useNavigate()
  const [revoking, setRevoking] = useState<OrganizationMember>()
  // A promotion to admin or owner waits here for its confirmation.
  const [promoting, setPromoting] = useState<{
    member: OrganizationMember
    role: MembershipRole
  }>()
  const promotion = useHeldDialogTarget(promoting)
  // So does taking the owner or admin role away, which switches keys off.
  const [demoting, setDemoting] = useState<{
    member: OrganizationMember
    role: MembershipRole
  }>()
  const demotion = useHeldDialogTarget(demoting)
  const [joining, setJoining] = useState(false)
  const [joinCount, setJoinCount] = useState(0)

  // The three the editor needs and the table does not: the workspaces to assign,
  // the budgets its ceiling picker offers, and what each workspace hands a new
  // member. Asked for when the editor opens rather than with the page, which is
  // the same rule `performance.md` states for mounting a modal: the table reads
  // one route, and these three follow only if somebody edits.
  const isEditing = Boolean(editingMember)
  // The demotion's confirmation names the workspaces the role alone reaches.
  const workspaces = useWorkspaces(isEditing || demotion.isOpen)
  const workspaceIds = useMemo(
    () => (workspaces.data ?? []).map((workspace) => workspace.id),
    [workspaces.data],
  )
  // The editor's alone, and kept through its exit; the confirmation needs none.
  const editedWorkspaces = useHeldDialogTarget(
    isEditing ? workspaceIds : undefined,
  )
  const workspaceDefaults = useAllWorkspaceBudgetDefaults(
    editedWorkspaces.held ?? NO_WORKSPACES,
  )
  const deploymentBudgets = useBudgets(isOperator && isEditing)
  const organizationBudgets = useOrganizationBudgets(!isOperator && isEditing)
  const budgets = isOperator ? deploymentBudgets : organizationBudgets

  const rows = useMemo(() => members.data?.data ?? [], [members.data])
  const demotedMember =
    rows.find(
      (row) =>
        row.organization_member_id ===
        demotion.held?.member.organization_member_id,
    ) ?? demotion.held?.member
  // Only before saving: the save refreshes the roster behind the open dialog.
  const isCheckingDemotion =
    demotion.isOpen &&
    !update.isPending &&
    (workspaces.isFetching || members.isFetching)

  // Removing the last member on a page leaves it empty while earlier pages
  // still hold rows. Adjusted during render, the way `TablePagination` adjusts
  // its own page box.
  if (page > 0 && members.data && !members.isFetching && rows.length === 0) {
    setPage(page - 1)
  }

  // Where a person is, and what they may spend there, straight off the row.
  const placementsByUser = useMemo(
    () =>
      new Map(
        rows.map((member) => [
          member.user_id,
          (member.workspaces ?? []).map((placement) => ({
            workspaceId: placement.workspace_id,
            workspaceName: placement.workspace_name,
            membershipId: placement.workspace_member_id,
            role: placement.role,
            ceiling: placement.ceiling ?? undefined,
          })),
        ]),
      ),
    [rows],
  )
  // What each workspace hands a new member: the aggregate default (the one
  // narrowed to no provider). The editor needs it for two reasons: to show what
  // someone would get, and to give a ceiling it creates the same cadence, rather
  // than one that silently never resets.
  const defaultByWorkspace = useMemo(
    () =>
      new Map(
        workspaceDefaults.data
          .filter(({ default: row }) => row.provider_key_id === null)
          .map(({ workspaceId, default: row }) => [workspaceId, row]),
      ),
    [workspaceDefaults.data],
  )
  const activeContext: OrganizationContext | undefined = context.data
  // The server refuses an admin who grants owner, so an admin is not offered it.
  const grantable = useMemo(
    () =>
      new Set<string>(
        grantableRoleOptions(activeContext?.role).map(({ value }) => value),
      ),
    [activeContext?.role],
  )
  const manages = canManage(activeContext)
  const editing = useHeldDialogTarget(
    rows.find((row) => memberRowKey(row) === editingMember),
  )
  const editingRow = editing.held

  // The limits a row's menu reads and changes, every one rather than a page
  // of them. Owners and admins only: anyone else is refused the read, so it
  // is not made.
  const ceilings = useAllSpendCeilings(manages)
  const ceilingList = useMemo(
    () => (manages ? (ceilings.data ?? []) : []),
    [manages, ceilings.data],
  )
  // Until the limits are read, nobody is offered a limit they may already
  // have.
  const ceilingsUnread = ceilings.data
    ? null
    : ceilings.isError
      ? "Could not read"
      : "Loading…"
  const columns = useMemo<DataTableColumn<OrganizationMember>[]>(() => {
    // Annotated here rather than inferred through the filter below, which would
    // otherwise widen every cell callback's parameter to `any`.
    const all: DataTableColumn<OrganizationMember>[] = [
      {
        id: "member",
        header: "Member",
        isRowHeader: true,
        placeholder: <MemberIdentityPlaceholder />,
        // Model access reads under the member's name rather than in a lane of
        // its own, so it is read once with the person it belongs to.
        cell: (member) => {
          const spendRow = member.attribution ?? undefined
          // Gated here rather than by `DEPLOYMENT_WIDE_COLUMNS`, which withholds
          // whole columns by id and cannot reach a value inside this cell.
          return (
            <MemberIdentityCell
              member={member}
              access={
                isOperator && spendRow
                  ? accessLabel(spendRow.allowed_models ?? undefined)
                  : undefined
              }
            />
          )
        },
      },
      {
        id: "role",
        header: "Organization role",
        placeholder: (
          <CellPlaceholder
            boxClassName="h-(--field-height)"
            barClassName="w-24"
          />
        ),
        cell: (member) => {
          const blocked = membershipChangeBlockedReason({
            member,
            context: activeContext,
            members: rows,
          })
          return (
            // `title` reaches a mouse; the reason is folded into the control's
            // own name so it reaches everyone else too. A disabled control is
            // not focusable, so an `aria-describedby` on it would never be
            // announced either.
            <span title={blocked}>
              <FilterSelect
                ariaLabel={
                  blocked
                    ? `Organization role for ${memberLabel(member)} (${blocked})`
                    : `Organization role for ${memberLabel(member)}`
                }
                value={member.role}
                disabled={Boolean(blocked) || update.isPending}
                // Their own role stays listed so the control can show it, even
                // where the caller could not give it (an owner, seen by an admin).
                options={MEMBERSHIP_ROLE_OPTIONS.filter(
                  (option) =>
                    option.value === member.role || grantable.has(option.value),
                )}
                onChange={(value) => {
                  const role = asMembershipRole(value)
                  if (!member.organization_member_id || !role) return
                  if (isPromotionToManager(member.role, role)) {
                    setPromoting({ member, role })
                  } else if (
                    // A membership that ended reaches nothing to lose.
                    member.status === "active" &&
                    isDemotionFromManager(member.role, role)
                  ) {
                    setDemoting({ member, role })
                    // The confirmation states both lists as fact, so it waits
                    // for a read newer than the minute either may be cached.
                    void workspaces.refetch()
                    void members.refetch()
                  } else {
                    update.mutate({
                      id: member.organization_member_id,
                      body: { role },
                    })
                  }
                }}
              />
            </span>
          )
        },
      },
      {
        id: "status",
        header: "Status",
        // Shown, not set. Each direction is a verb in the Actions column with
        // its own rules: Remove ends a membership behind a
        // confirmation, Restore is refused for every reason but a removal, and
        // an invitation is accepted by its holder. A picker over the statuses
        // could express none of that, and would make an unconfirmed removal the
        // same gesture as a role change.
        cell: (member) => {
          const spendRow = member.attribution ?? undefined
          const reason = member.ended_reason
          // Blocked outranks the membership status here: the membership is
          // active, and every request the person makes is still refused, which
          // is what someone reading this column wants to know.
          return (
            <div className="flex flex-col gap-0.5">
              {spendRow?.blocked ? (
                <StatusMark status="blocked" />
              ) : (
                <StatusMark
                  status={invitationExpired(member) ? "expired" : member.status}
                  reason={reason ?? undefined}
                />
              )}
              {reason ? (
                <span className="text-caption">
                  {ENDED_REASONS[reason].caption}
                </span>
              ) : null}
            </div>
          )
        },
      },
      {
        id: "workspaces",
        header: "Workspaces",
        placeholder: <CellPlaceholder boxClassName="text-xs" />,
        // A toggle rather than chips: the budget someone holds in a workspace is
        // the other half of the answer, and neither fits in a cell beside the
        // other. The detail panel below carries both.
        cell: (member) => {
          const placements = member.user_id
            ? (placementsByUser.get(member.user_id) ?? [])
            : []
          const isEverywhere =
            member.status === "active" && isManagementRole(member.role)
          // Someone in every workspace has only the ones that limit them named.
          const named = isEverywhere
            ? placements.filter((one) => one.ceiling != null)
            : placements
          if (!isEverywhere && named.length === 0) {
            return <span className="text-caption">None</span>
          }
          // Names in prose rather than chips: a chip is a box, and a cell of
          // three boxes was the loudest thing in a row whose subject is a
          // person. The ceiling stays with the workspace it applies to, in the
          // quieter ink, because it is a qualifier on the name and not a second
          // fact beside it.
          return (
            <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs">
              {isEverywhere ? (
                <span className="text-foreground">Every workspace</span>
              ) : null}
              {named.map((placement, index) => (
                <span
                  key={placement.workspaceId}
                  className="flex items-center gap-2"
                >
                  {index > 0 || isEverywhere ? (
                    <span aria-hidden className="text-subtle">
                      ·
                    </span>
                  ) : null}
                  <span className="text-foreground">
                    {placement.workspaceName}
                  </span>
                  {placement.ceiling?.max_budget != null ? (
                    <span className="text-subtle tabular-nums">
                      {formatUsd(placement.ceiling.max_budget)}
                    </span>
                  ) : null}
                </span>
              ))}
            </div>
          )
        },
      },
      {
        id: "spend",
        header: "Spend",
        align: "end",
        cell: (member) => {
          const spendRow = member.attribution ?? undefined
          // No gateway `users` row, which $0 would misreport as no spend.
          if (!spendRow) {
            return <span className="text-caption">&mdash;</span>
          }
          return (
            <div className="flex flex-col items-end gap-0.5">
              <span className="text-body">{formatUsd(spendRow.spend)}</span>
              {spendRow.reserved > 0 ? (
                <span className="text-caption">
                  {formatUsd(spendRow.reserved)} in flight
                </span>
              ) : null}
            </div>
          )
        },
      },
      {
        id: "actions",
        // The menu names its row, so the header is for screen readers.
        header: <span className="sr-only">Actions</span>,
        align: "end",
        placeholder: <RowMenuPlaceholder />,
        cell: (member) => {
          const blocked = membershipChangeBlockedReason({
            member,
            context: activeContext,
            members: rows,
          })
          // An invited row's actions are about its link, expired or not: Reissue
          // sends a new one (the way back for a lost link), Revoke withdraws
          // it. It has nothing to demote or reassign yet, and Remove would do
          // the wrong thing on a pending invitation.
          if (member.status === "invited" && member.invitation_id) {
            const invitationId = member.invitation_id
            return (
              <RowMenu
                label={`Actions for ${memberLabel(member)}`}
                actions={[
                  {
                    id: "reissue",
                    label: "Reissue invitation",
                    hint: "Sends a new link; the old one stops working",
                    icon: FiSend,
                    isDisabled: !manages || reissue.isPending,
                    run: () =>
                      reissue.mutate(invitationId, { onSuccess: setReissued }),
                  },
                  {
                    id: "revoke",
                    label: "Revoke invitation…",
                    hint: "Withdraws the link before it is used",
                    icon: FiXCircle,
                    isDisabled: !manages,
                    isDestructive: true,
                    run: () => setRevoking(member),
                  },
                ]}
              />
            )
          }
          // A membership that has already ended has nothing to remove, so its row
          // offers the one verb that puts it back and the one read that still
          // means something. Its role stays editable in the Role column, which
          // is what the membership comes back at.
          if (member.status === "suspended") {
            const restoreBlocked = restoreBlockedReason({
              member,
              context: activeContext,
            })
            const memberId = member.organization_member_id
            return (
              <RowMenu
                label={`Actions for ${memberLabel(member)}`}
                actions={[
                  ...(memberId
                    ? [
                        {
                          id: "restore",
                          label: "Restore",
                          // The reason it is refused is the hint, so it reaches
                          // everyone who opens the menu and not only a pointer.
                          hint:
                            restoreBlocked ||
                            "Their membership grants access again",
                          icon: FiUserPlus,
                          isDisabled:
                            Boolean(restoreBlocked) || restore.isPending,
                          run: () => restore.mutate(memberId),
                        },
                      ]
                    : []),
                  ...(attributionId(member)
                    ? [sessionsAction(member, navigate)]
                    : []),
                ]}
              />
            )
          }
          // Blocking stops this person's keys from making requests without
          // touching their membership or their spend history, which is a
          // different act from removing them from the organization. It writes
          // the gateway's `users` row, so a member with no attribution row has
          // nothing to block and the action is absent rather than disabled.
          const spendRow = member.attribution ?? undefined
          const memberId = member.organization_member_id
          const ownLimit = limitsOnPerson(ceilingList, member).own
          return (
            <RowMenu
              label={`Actions for ${memberLabel(member)}`}
              actions={[
                ...(manages
                  ? [
                      {
                        id: "edit",
                        label: "Edit member…",
                        hint:
                          isOperator && spendRow
                            ? "Their workspaces, roles, budgets, model access and tool access"
                            : "Their workspaces, roles and budgets",
                        icon: FiEdit2,
                        run: () => setEditingMember(memberRowKey(member)),
                      },
                    ]
                  : []),
                ...(manages && memberId
                  ? [
                      {
                        id: "limit",
                        label: ownLimit
                          ? "Change spend limit…"
                          : "Set spend limit…",
                        hint:
                          ceilingsUnread ??
                          (ownLimit
                            ? limitLine(ownLimit)
                            : "What they may spend, across every workspace and key"),
                        isDisabled: ceilingsUnread !== null,
                        icon: FiDollarSign,
                        run: () =>
                          setLimiting({
                            scope: "org_member",
                            scopeId: memberId,
                            name: memberLabel(member),
                            own: ownLimit,
                          }),
                      },
                    ]
                  : []),
                ...(attributionId(member)
                  ? [sessionsAction(member, navigate)]
                  : []),
                ...(manages && spendRow
                  ? [
                      {
                        id: "block",
                        label: spendRow.blocked ? "Unblock" : "Block",
                        hint: spendRow.blocked
                          ? "Their requests go through again"
                          : "Their requests are refused until you unblock them",
                        icon: spendRow.blocked ? FiCheckCircle : FiSlash,
                        isDisabled: updateUser.isPending,
                        run: () => {
                          const id = member.attribution_user_id ?? ""
                          if (spendRow.blocked) {
                            updateUser.mutate({ id, body: { blocked: false } })
                            return
                          }
                          const label = memberLabel(member)
                          // The call's own promise: a toast's Undo would
                          // otherwise take over this call's `onSuccess`.
                          updateUser
                            .mutateAsync({ id, body: { blocked: true } })
                            .then(() =>
                              toast.show({
                                title: "Member blocked",
                                description: label,
                                actionLabel: "Undo",
                                onAction: () =>
                                  updateUser.mutate({
                                    id,
                                    body: { blocked: false },
                                  }),
                              }),
                            )
                            .catch(() => {})
                        },
                      },
                    ]
                  : []),
                {
                  id: "remove",
                  label: "Remove…",
                  // The reason a removal is refused is the hint, so it reaches
                  // everyone who opens the menu and not only a pointer.
                  hint: blocked || "Takes them out of the organization",
                  icon: FiUserMinus,
                  isDisabled: Boolean(blocked),
                  isDestructive: true,
                  run: () => setRemoving(member),
                },
              ]}
            />
          )
        },
      },
    ]
    return all.filter(
      (column) => isOperator || !DEPLOYMENT_WIDE_COLUMNS.has(column.id),
    )
  }, [
    activeContext,
    grantable,
    rows,
    update.isPending,
    update.mutate,
    members.refetch,
    workspaces.refetch,
    manages,
    isOperator,
    updateUser.isPending,
    updateUser.mutate,
    updateUser.mutateAsync,
    toast,
    reissue.isPending,
    reissue.mutate,
    restore.isPending,
    restore.mutate,
    placementsByUser,
    ceilingList,
    ceilingsUnread,
    navigate,
  ])

  return (
    <div className="flex flex-col">
      <PageIntro
        title="Members"
        action={
          manages ? (
            // It stays on screen while its dialog is open, which sits over the
            // page rather than in place of it.
            <Button
              variant="primary"
              onPress={() => {
                setJoinCount((count) => count + 1)
                setJoining(true)
              }}
            >
              Invite member
            </Button>
          ) : null
        }
      />

      <div className="-mt-2 mb-4 max-w-[38.75rem]">
        <Disclosure heading="How roles work">
          <div className="flex flex-col gap-2 text-sm text-muted">
            <p>
              Roles are fixed. Owners and admins are members of every workspace.
              They manage the organization (its workspaces, provider keys,
              guardrails, pricing and this roster) and read its usage in full,
              while members and viewers read the workspaces they belong to. No
              role set here reaches the deployment's own pages, such as Settings
              and Accounts, which belong to whoever operates the gateway. A
              person's role inside one workspace can also be set on People, with
              that workspace selected.
            </p>
            {/* Access and Spend are shown only to an operator, so only an
                operator is told about them. */}
            {isOperator ? (
              <p>
                Budgets and API keys do not attach to this list; they attach to
                the gateway identity a member is linked to, which is what lets a
                key be issued to them by name. A member with no such link yet
                shows no access or spend, and cannot own a key until one exists.
              </p>
            ) : null}
          </div>
        </Disclosure>
      </div>

      {/* `remove.error`/`revoke.error` are deliberately absent: their confirm
          dialogs render each mutation's error themselves, and listing it here
          too paints the same message twice, once behind the open dialog. */}
      <ErrorBanner
        error={
          context.error ??
          members.error ??
          update.error ??
          // The reads and the writes the row's own controls use. Without these a
          // failed roster renders the access, workspace and spend cells empty as
          // though the member simply had none, and a refused Block or Reissue
          // says nothing.
          updateUser.error ??
          reissue.error ??
          // Restore has no confirmation of its own, so its refusal, which is
          // the usual answer for a reason other than a removal, surfaces here.
          restore.error ??
          workspaces.error
        }
      />

      {/* Withheld until the context answers. Rendering the refusal first shows
          an owner "you cannot change memberships" for one paint and then takes
          it back, which reads as a permissions bug rather than a load. */}
      {context.isLoading || manages ? null : (
        <InfoBanner>
          Only organization owners and admins can change memberships.
        </InfoBanner>
      )}

      {/* Keyed on the open count, so each open remounts a blank form. Clearing
          the draft on close instead would blank the fields while the dialog is
          still animating away. */}
      <InviteMemberForm
        key={`invite-${joinCount}`}
        isOpen={joining}
        onClose={() => setJoining(false)}
      />

      {reissued ? (
        <InvitationLinkDialog
          result={reissued}
          isOpen
          onClose={() => setReissued(undefined)}
          title="Invitation reissued"
        />
      ) : null}

      {/* Keyed on the row and the opening: its fields seed from the member on
          mount only, so the next Edit has to arrive at a fresh form. Kept
          mounted through the exit, which `isOpen` plays. */}
      {editingRow ? (
        <MemberEditor
          key={`${memberRowKey(editingRow)}:${editing.generation}`}
          isOpen={editing.isOpen}
          member={editingRow}
          spendRow={editingRow.attribution ?? undefined}
          isOperator={isOperator}
          workspaces={workspaces.data ?? []}
          budgets={budgets.data ?? []}
          budgetsKnown={budgets.isSuccess}
          defaultByWorkspace={defaultByWorkspace}
          defaultsLoaded={workspaceDefaults.loaded}
          placements={
            editingRow.user_id
              ? (placementsByUser.get(editingRow.user_id) ?? [])
              : []
          }
          onClose={() => setEditingMember(undefined)}
        />
      ) : null}

      {manages ? (
        <div className="mb-3">
          <TabRow wraps>
            <Tab
              isActive={!endedReason}
              onPress={() => {
                setEndedReason("")
                setPage(0)
              }}
            >
              In the organization
            </Tab>
            {endedReasonTabs.map(([reason, words]) => (
              <Tab
                key={reason}
                isActive={endedReason === reason}
                onPress={() => {
                  setEndedReason(reason)
                  setPage(0)
                }}
              >
                {words.label}
              </Tab>
            ))}
          </TabRow>
        </div>
      ) : null}

      <TableScrollFrame className="otari-members-table">
        <DataTable
          mobileLayout="cards"
          ariaLabel="Organization members"
          columns={columns}
          rows={rows}
          getRowKey={memberRowKey}
          isLoading={members.isLoading}
          // In the default view the caller is a member, so there is a row at
          // least. Any other view is empty until a membership ends that way.
          loadingRows={1}
          emptyContent={
            endedReason ? ENDED_REASONS[endedReason].empty : "No members yet."
          }
        />
      </TableScrollFrame>
      <TablePagination
        page={page}
        pageSize={pageSize}
        total={members.data?.count ?? null}
        rowsOnPage={rows.length}
        onPageChange={setPage}
        onPageSizeChange={(size) => {
          setPageSize(size)
          setPage(0)
        }}
        isFetching={members.isFetching}
        label="members"
      />

      {limiting ? (
        <SetLimitDialog
          key={limiting.scopeId}
          target={limiting}
          {...limitDialogCopy(limiting)}
          onClose={() => setLimiting(undefined)}
        />
      ) : null}
      <ConfirmDialog
        isOpen={removing !== undefined}
        onOpenChange={(open) => {
          if (!open) setRemoving(undefined)
        }}
        heading="Remove member"
        body={
          <>
            Remove <strong>{removing ? memberLabel(removing) : ""}</strong> from
            this organization? The membership is suspended rather than deleted,
            so anything already attributed to them still resolves, and the row
            leaves this roster. Adding the same address again revives that
            membership rather than starting a second one.
          </>
        }
        confirmLabel="Remove member"
        isPending={remove.isPending}
        error={remove.error}
        onConfirm={() => {
          if (removing?.organization_member_id) {
            remove.mutate(removing.organization_member_id, {
              onSuccess: () => setRemoving(undefined),
            })
          }
        }}
      />

      <ConfirmDialog
        isOpen={promotion.isOpen}
        onOpenChange={(open) => {
          if (!open) setPromoting(undefined)
        }}
        heading={`Make ${promotion.held ? memberLabel(promotion.held.member) : ""} an organization ${promotion.held?.role ?? ""}?`}
        body={
          promotion.held?.role === "owner"
            ? "Owners are members of every workspace in this organization and manage all of them, along with people, limits, providers and billing. They can also make other people owners."
            : "Admins are members of every workspace in this organization and manage all of them. They can also manage people, limits, providers and billing."
        }
        confirmLabel={
          promotion.held?.role === "owner" ? "Make owner" : "Make admin"
        }
        confirmVariant="primary"
        isPending={update.isPending}
        onConfirm={() => {
          const id = promoting?.member.organization_member_id
          if (id && promoting) {
            // Closed either way: a refusal shows in the page's banner, beside
            // the role it left unchanged.
            update.mutate(
              { id, body: { role: promoting.role } },
              { onSettled: () => setPromoting(undefined) },
            )
          }
        }}
      />

      <ConfirmDialog
        isOpen={demotion.isOpen}
        onOpenChange={(open) => {
          if (!open) setDemoting(undefined)
        }}
        heading={`Make ${demotion.held ? memberLabel(demotion.held.member) : ""} an organization ${demotion.held?.role ?? ""}?`}
        body={
          !isCheckingDemotion ? (
            <div className="flex flex-col gap-3">
              {demotion.held
                ? demotionWarnings({
                    role: demotion.held.role,
                    placements: demotedMember?.workspaces ?? [],
                    workspaces:
                      workspaces.isError || members.isError
                        ? undefined
                        : workspaces.data,
                  }).map((warning) => <p key={warning}>{warning}</p>)
                : null}
            </div>
          ) : (
            "Checking which workspaces they lose…"
          )
        }
        confirmLabel={
          demotion.held?.role === "viewer" ? "Make viewer" : "Make member"
        }
        isPending={update.isPending}
        isConfirmDisabled={isCheckingDemotion}
        onConfirm={() => {
          const id = demoting?.member.organization_member_id
          if (id && demoting) {
            update.mutate(
              { id, body: { role: demoting.role } },
              { onSettled: () => setDemoting(undefined) },
            )
          }
        }}
      />

      <ConfirmDialog
        isOpen={revoking !== undefined}
        onOpenChange={(open) => {
          if (!open) setRevoking(undefined)
        }}
        heading="Revoke invitation"
        body={
          <>
            Revoke the invitation to{" "}
            <strong>{revoking ? memberLabel(revoking) : ""}</strong>? Their
            accept link stops working, and the membership is suspended rather
            than deleted. Inviting the same address again revives it.
          </>
        }
        confirmLabel="Revoke invitation"
        isPending={revoke.isPending}
        error={revoke.error}
        onConfirm={() => {
          if (revoking?.invitation_id) {
            revoke.mutate(revoking.invitation_id, {
              onSuccess: () => setRevoking(undefined),
            })
          }
        }}
      />
    </div>
  )
}
