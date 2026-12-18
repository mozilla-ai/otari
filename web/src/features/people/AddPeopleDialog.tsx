import { useId, useState } from "react"
import type {
  BulkInvitations,
  OrganizationInvitation,
  OrganizationMember,
  WorkspaceMemberRole,
} from "@/client"
import { Button } from "@/design-system/actions/Button"
import { CopyButton } from "@/design-system/actions/CopyButton"
import type { RowMenuAction } from "@/design-system/actions/RowMenu"
import { errorMessage } from "@/design-system/feedback/errorMessage"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { MultiSelect } from "@/design-system/forms/MultiSelect"
import { Select } from "@/design-system/forms/Select"
import { Chip, type ChipTone } from "@/design-system/indicators/Chip"
import { memberLabel } from "@/features/organization/roles"
import { useInvitationActions } from "@/features/organization/useInvitationActions"
import {
  type AdditionResult,
  addableMembers,
  additionResults,
  addressProblem,
  asWorkspaceRole,
  entryStatus,
  invitationRoleFor,
  inviteNotice,
  planAdditions,
  RESULT_WORDS,
  replacementNote,
  resultTitle,
  submitLabel,
  unfinishedProblem,
  WORKSPACE_ROLE_OPTIONS,
  workspaceNames,
} from "@/features/people/addPeople"
import {
  MAX_ADDRESSES,
  useBulkInviteOrganizationMembers,
  useOrganizationContext,
  useOrganizationInvitationsTo,
} from "@/shared/api/organizations"
import { useAddWorkspaceMember, useWorkspaces } from "@/shared/api/workspaces"
import { looksLikeAddress, splitRecipients } from "@/shared/helpers/addresses"
import { mailDelivers } from "@/shared/helpers/bootstrap"
import { absoluteDashboardLink } from "@/shared/helpers/dashboardLink"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDeployment } from "@/shared/hooks/useDeployment"

const MEMBER_PREFIX = "member:"

const STATUS_INK = {
  muted: "text-muted",
  accent: "text-info",
  warning: "text-warning",
  danger: "text-danger",
} as const

const RESULT_TONES: Readonly<Record<AdditionResult["status"], ChipTone>> = {
  added: "success",
  invited: "accent",
  here: "neutral",
  failed: "danger",
}

/**
 * Send again and Cancel invitation beside a person in the dialog, for whoever
 * may: the same actions, refusals and confirmations as the invitations table.
 */
function InvitationButtons({
  invitation,
  actionsFor,
}: {
  invitation: OrganizationInvitation
  actionsFor: (invitation: OrganizationInvitation) => RowMenuAction[]
}) {
  const actions = actionsFor(invitation)
  const reasonId = useId()
  return (
    <span className="flex flex-col gap-1">
      <span className="flex flex-wrap gap-2">
        {actions.map((one) => (
          <Button
            key={one.id}
            size="sm"
            variant={one.isDestructive ? "danger" : "ghost"}
            className="max-md:min-h-11"
            isDisabled={one.isDisabled}
            aria-label={`${one.label} for ${invitation.email}`}
            aria-describedby={
              one.isDisabled && one.hint ? `${reasonId}-${one.id}` : undefined
            }
            onPress={one.run}
          >
            <one.icon aria-hidden className="size-4" />
            {one.label}
          </Button>
        ))}
      </span>
      {actions.map((one) =>
        one.isDisabled && one.hint ? (
          <span
            key={one.id}
            id={`${reasonId}-${one.id}`}
            className="text-caption"
          >
            {one.hint}
          </span>
        ) : null,
      )}
    </span>
  )
}

/**
 * Add people to one workspace, from inside the organization or outside it.
 * Someone already in the organization is added to the workspace straight away;
 * anyone else is invited to the organization with this workspace attached,
 * which only an organization owner or admin may do. Every typed address is
 * checked against the organization's invitations before anything is sent, so
 * an address already invited, invited elsewhere, or whose invitation expired
 * says so beside it. The result lists what happened to each person.
 */
export function AddPeopleDialog({
  isOpen,
  onOpenChange,
  workspaceId,
  workspaceName,
  members,
  canInvite,
}: {
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  workspaceId: string
  workspaceName: string
  /** The organization's roster, which every address is matched against. */
  members: readonly OrganizationMember[]
  /** Whether the caller may invite people to the organization. */
  canInvite: boolean
}) {
  const add = useAddWorkspaceMember()
  const invite = useBulkInviteOrganizationMembers()
  const { mail } = useDeployment()
  // Each chosen person: `member:<user id>` for someone picked from the
  // organization, the address itself for anything typed or pasted.
  const [entries, setEntries] = useState<string[]>([])
  const [role, setRole] = useState<WorkspaceMemberRole>("member")
  const [isPending, setPending] = useState(false)
  const [isChecked, setChecked] = useState(false)
  const [results, setResults] = useState<AdditionResult[]>()
  // What the last change to the chips did, for a screen reader.
  const [announcement, setAnnouncement] = useState("")
  // What is typed in the field and not yet a chip.
  const [query, setQuery] = useState("")

  const { workspaces } = useSelectedWorkspace()
  const organizationName =
    useOrganizationContext().data?.organization.name ?? "the organization"
  const candidates = addableMembers(members, workspaceId)
  const byUser = new Map(
    members.flatMap((member) =>
      member.user_id ? [[member.user_id, member] as const] : [],
    ),
  )
  const picked = entries.flatMap((entry) =>
    entry.startsWith(MEMBER_PREFIX) ? [entry.slice(MEMBER_PREFIX.length)] : [],
  )
  const addresses = entries.filter((entry) => !entry.startsWith(MEMBER_PREFIX))
  // Every address already chosen, a picked member's included, lowercased.
  const chosenAddresses = () =>
    new Set(
      entries
        .map((entry) =>
          entry.startsWith(MEMBER_PREFIX)
            ? (byUser.get(entry.slice(MEMBER_PREFIX.length))?.email ?? entry)
            : entry,
        )
        .map((one) => one.toLowerCase()),
    )
  const problem =
    unfinishedProblem(query, chosenAddresses(), candidates) ??
    addressProblem(addresses, picked.length)
  // Past the limit the lookup cannot answer for every address, so that is said
  // at once rather than after a submit the waiting button would not allow.
  const shownProblem =
    isChecked || addresses.length > MAX_ADDRESSES ? problem : undefined
  const activeAddresses = new Set(
    members.flatMap((member) =>
      member.status === "active" && member.email
        ? [member.email.toLowerCase()]
        : [],
    ),
  )
  // Someone who may not invite reads only the invitations into this workspace,
  // which are the ones that change what they can do here.
  const lookup = useOrganizationInvitationsTo(
    addresses.filter(
      (one) => looksLikeAddress(one) && !activeAddresses.has(one.toLowerCase()),
    ),
    canInvite ? "" : workspaceId,
  )
  const invitations = {
    addresses: new Set(lookup.data?.addresses ?? []),
    invitations: lookup.data?.invitations ?? [],
    isFailed: lookup.isError,
  }
  const actions = useInvitationActions()
  const known = workspaceNames(members, workspaces)
  // An invitation can name a workspace nobody in the roster is in yet.
  const allWorkspaces = useWorkspaces(
    canInvite &&
      invitations.invitations.some((one) =>
        one.workspaces.some((place) => !known.has(place.workspace_id)),
      ),
  )
  const names = workspaceNames(members, [
    ...(allWorkspaces.data ?? []).map((one) => ({
      workspace_id: one.id,
      name: one.name,
    })),
    ...workspaces,
  ])
  const invitationTo = (label: string) =>
    invitations.invitations.find(
      (one) => one.email.toLowerCase() === label.toLowerCase(),
    )
  const planFor = (only?: string) =>
    planAdditions({
      addresses:
        only === undefined
          ? addresses
          : only.startsWith(MEMBER_PREFIX)
            ? []
            : [only],
      pickedUserIds:
        only === undefined
          ? picked
          : only.startsWith(MEMBER_PREFIX)
            ? [only.slice(MEMBER_PREFIX.length)]
            : [],
      members,
      invitations,
      workspaceId,
      canInvite,
      names,
    })
  const plan = planFor()
  // A lookup still refreshing, after a cancel for one, can plan from an
  // invitation that is already gone.
  const isChecking =
    lookup.isFetching || plan.some((step) => step.kind === "checking")
  const labelOf = (entry: string) => {
    if (!entry.startsWith(MEMBER_PREFIX)) return entry
    const member = byUser.get(entry.slice(MEMBER_PREFIX.length))
    return member ? memberLabel(member) : entry
  }
  const statusOf = (entry: string) =>
    entry.startsWith(MEMBER_PREFIX) || looksLikeAddress(entry)
      ? entryStatus(planFor(entry)[0], true)
      : entryStatus(undefined, false)
  // Why a chosen person will not be added, or what inviting them replaces,
  // said before submit.
  const held = entries.flatMap((entry) => {
    const step = planFor(entry)[0]
    if (step?.kind === "skip" || step?.kind === "refuse") {
      return [{ entry, detail: step.detail, invitation: step.invitation }]
    }
    if (step?.kind === "invite" && step.replaces) {
      return [
        {
          entry,
          detail: replacementNote({
            replaces: step.replaces,
            role,
            workspaceId,
            workspaceName,
            names,
          }),
          invitation: undefined,
        },
      ]
    }
    return []
  })
  const notice = inviteNotice({
    plan,
    role,
    organizationName,
    workspaceName,
    isMailed: mailDelivers(mail),
  })

  const described = (added: readonly string[]) =>
    added
      .map((entry) => `${labelOf(entry)}, ${statusOf(entry).word}`)
      .join("; ")

  const choose = (next: string[]) => {
    const added = next.filter((entry) => !entries.includes(entry))
    const removed = entries.filter((entry) => !next.includes(entry))
    actions.clearError()
    setEntries(next)
    setAnnouncement(
      added.length > 0
        ? `Added ${described(added)}.`
        : removed.length > 0
          ? `Removed ${removed.map(labelOf).join(", ")}.`
          : "",
    )
  }

  // Typed or pasted text: an address an addable member holds becomes that
  // member, and anyone already chosen is not chosen twice.
  const createEntries = (typed: string[]) => {
    const next = [...entries]
    const taken = chosenAddresses()
    for (const text of typed) {
      const key = text.toLowerCase()
      if (taken.has(key)) continue
      taken.add(key)
      const member = candidates.find(
        (one) => one.email?.toLowerCase() === key && one.user_id,
      )
      next.push(member ? `${MEMBER_PREFIX}${member.user_id}` : text)
    }
    choose(next)
  }

  const close = () => {
    actions.clearError()
    onOpenChange(false)
    setEntries([])
    setQuery("")
    setRole("member")
    setChecked(false)
    setResults(undefined)
    setAnnouncement("")
  }

  // Sends the plan the dialog shows, read at the time it opened, so nothing
  // goes out that the preview did not list.
  const submit = async () => {
    setChecked(true)
    if (problem || isChecking) return
    actions.clearError()
    const emailsToInvite = plan.flatMap((step) =>
      step.kind === "invite" ? [step.label] : [],
    )
    setPending(true)
    const [added, invited] = await Promise.all([
      Promise.all(
        plan.flatMap((step) =>
          step.kind === "add"
            ? [
                add
                  .mutateAsync({ workspaceId, userId: step.userId, role })
                  .then(
                    () => undefined,
                    (error: unknown) => errorMessage(error),
                  ),
              ]
            : [],
        ),
      ),
      emailsToInvite.length > 0
        ? invite
            .mutateAsync({
              emails: emailsToInvite,
              role: invitationRoleFor(role),
              workspace_assignments: [{ workspace_id: workspaceId, role }],
            })
            .then(
              (result): BulkInvitations => result,
              (error: unknown) => ({ error: errorMessage(error) }),
            )
        : undefined,
    ])
    setPending(false)
    setResults(
      additionResults({
        plan,
        role,
        added,
        invited,
        workspaceId,
        workspaceName,
        names,
      }),
    )
  }

  if (results) {
    const hasLinks = results.some((one) => one.acceptLink)
    return (
      <>
        <FormDialog
          isOpen={isOpen}
          onOpenChange={(open) => {
            if (!open) close()
          }}
          title={resultTitle(results, workspaceName)}
          description={
            hasLinks
              ? "Nobody was emailed these invitation links, so share each one with the person it names."
              : undefined
          }
          isDismissable={!hasLinks}
          submitLabel="Done"
          hideCancel
          isPending={false}
          isCloseBlocked={actions.isPending}
          error={actions.error}
          onSubmit={close}
        >
          <ul
            aria-label="What happened"
            className="flex flex-col border-y border-border-subtle"
          >
            {results.map((one) => {
              const link = one.acceptLink
                ? absoluteDashboardLink(one.acceptLink)
                : ""
              // A refusal the server gave because the address already holds an
              // invitation: the fresh lookup after the write finds it.
              const found =
                canInvite && one.status === "failed"
                  ? invitationTo(one.label)
                  : undefined
              const standing = found?.state === "pending" ? found : undefined
              return (
                <li
                  key={one.label}
                  className="flex flex-col gap-1 border-b border-border-subtle py-3 last:border-b-0"
                >
                  <span className="flex items-center justify-between gap-3">
                    <span className="min-w-0 break-all text-sm text-foreground">
                      {one.label}
                    </span>
                    <Chip tone={RESULT_TONES[one.status]}>
                      {RESULT_WORDS[one.status]}
                    </Chip>
                  </span>
                  {one.detail ? (
                    <span
                      className={`text-caption ${one.status === "failed" ? "text-danger" : ""}`}
                    >
                      {one.detail}
                    </span>
                  ) : null}
                  {standing ? (
                    <InvitationButtons
                      invitation={standing}
                      actionsFor={actions.actionsFor}
                    />
                  ) : null}
                  {link ? (
                    <span className="flex items-start gap-2">
                      <span className="min-w-0 flex-1 break-all text-caption">
                        {link}
                      </span>
                      <CopyButton
                        value={link}
                        label={`Copy ${one.label}’s link`}
                      />
                    </span>
                  ) : null}
                </li>
              )
            })}
          </ul>
        </FormDialog>
        {actions.dialogs}
      </>
    )
  }

  // The actions' dialogs are the form's siblings, not its children: a submit
  // inside a portal still bubbles through the React tree to an enclosing form.
  return (
    <>
      <FormDialog
        isOpen={isOpen}
        onOpenChange={(open) => {
          if (!open) close()
          else onOpenChange(true)
        }}
        title={`Add people to ${workspaceName}`}
        description="People already in the organization are added right away."
        submitLabel={submitLabel(plan)}
        isPending={isPending}
        isCloseBlocked={actions.isPending}
        isSubmitDisabled={isChecking}
        error={actions.error ?? lookup.error}
        isDirty={entries.length > 0}
        footerNotice={notice}
        onSubmit={() => void submit()}
      >
        {/* Locked while anything is on its way, so its answer still matches
            what the dialog shows. */}
        <fieldset
          disabled={isPending || actions.isPending}
          className="grid min-w-0 gap-4"
        >
          <MultiSelect
            label="People"
            options={candidates.map((member) => ({
              id: `${MEMBER_PREFIX}${member.user_id}`,
              label: memberLabel(member),
              hint:
                member.email && member.email !== memberLabel(member)
                  ? member.email
                  : undefined,
            }))}
            value={entries}
            onChange={choose}
            onQueryChange={setQuery}
            searchPlaceholder={
              canInvite
                ? "Search the organization, or enter email addresses"
                : "Search the organization"
            }
            emptyMessage={
              canInvite
                ? "Nobody else in the organization. Enter an email address to invite someone."
                : "Everyone in the organization is already here."
            }
            noMatchesMessage="Nobody in the organization matches."
            countNoun={{ one: "person chosen", other: "people chosen" }}
            create={{
              accepts: looksLikeAddress,
              split: splitRecipients,
              label: (query) =>
                canInvite ? `Invite ${query}` : `Add ${query}`,
              onCreate: createEntries,
            }}
            renderChip={(entry) => {
              const status = statusOf(entry)
              return (
                <span className="inline-flex flex-wrap items-baseline gap-x-1.5">
                  <span>{labelOf(entry)}</span>
                  <span className={STATUS_INK[status.tone]}>
                    · {status.word}
                  </span>
                </span>
              )
            }}
            description={
              canInvite
                ? "Paste several addresses at once, separated by commas, spaces or new lines."
                : "Only an organization owner or admin can invite someone who is not in the organization yet."
            }
            isInvalid={shownProblem !== undefined}
            errorMessage={shownProblem}
            shouldReserveMessage={false}
          />
          {held.length > 0 ? (
            <ul aria-label="Before you add" className="flex flex-col gap-2">
              {held.map((one) => (
                <li key={one.entry} className="flex flex-col gap-1">
                  <span className="text-caption">
                    <span className="text-foreground">
                      {labelOf(one.entry)}
                    </span>
                    : {one.detail}
                  </span>
                  {one.invitation && canInvite ? (
                    <InvitationButtons
                      invitation={one.invitation}
                      actionsFor={actions.actionsFor}
                    />
                  ) : null}
                </li>
              ))}
            </ul>
          ) : null}
          <Select
            label="Workspace role"
            value={role}
            onChange={(value) => setRole(asWorkspaceRole(value) ?? "member")}
            options={WORKSPACE_ROLE_OPTIONS}
            shouldReserveMessage={false}
          />
          <span aria-live="polite" className="sr-only">
            {announcement}
          </span>
        </fieldset>
      </FormDialog>
      {actions.dialogs}
    </>
  )
}
