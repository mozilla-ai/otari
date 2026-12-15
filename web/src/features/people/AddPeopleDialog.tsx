import { useState } from "react"
import type {
  BulkInviteOrganizationMembersResult,
  OrganizationMember,
  WorkspaceMemberRole,
} from "@/client"
import { CopyButton } from "@/design-system/actions/CopyButton"
import { errorMessage } from "@/design-system/feedback/errorMessage"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { MultiSelect } from "@/design-system/forms/MultiSelect"
import { Select } from "@/design-system/forms/Select"
import { Chip, type ChipTone } from "@/design-system/indicators/Chip"
import { memberLabel } from "@/features/organization/roles"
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
  resultTitle,
  submitLabel,
  WORKSPACE_ROLE_OPTIONS,
  workspaceNames,
} from "@/features/people/addPeople"
import {
  useBulkInviteOrganizationMembers,
  useOrganizationContext,
} from "@/shared/api/organizations"
import { useAddWorkspaceMember } from "@/shared/api/workspaces"
import { looksLikeAddress } from "@/shared/helpers/addresses"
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
 * Add people to one workspace, from inside the organization or outside it.
 * Someone already in the organization is added to the workspace straight away;
 * anyone else is invited to the organization with this workspace attached,
 * which only an organization owner or admin may do. The result lists what
 * happened to each person.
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
  // Everything is judged against the time the dialog opened, chips and submit
  // alike: an invitation that expires meanwhile is not replaced unannounced.
  const [openedAt] = useState(() => Date.now())
  // What is typed in the field and not yet a chip.
  const [query, setQuery] = useState("")

  const { memberships } = useSelectedWorkspace()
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
  // An address typed but not yet a chip: refused rather than sent unseen or
  // left out. Other text left in the field is a search, which survives a pick.
  const typed = query.trim()
  const unfinished =
    looksLikeAddress(typed) && !chosenAddresses().has(typed.toLowerCase())
      ? typed
      : ""
  const problem = unfinished
    ? `“${unfinished}” is not added yet. Press Enter to add it, or clear it.`
    : addressProblem(addresses, picked.length)
  const shownProblem = isChecked ? problem : undefined
  const names = workspaceNames(members, memberships)
  const planFor = (at: number, only?: string) =>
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
      workspaceId,
      canInvite,
      now: at,
      names,
    })
  const plan = planFor(openedAt)
  const labelOf = (entry: string) => {
    if (!entry.startsWith(MEMBER_PREFIX)) return entry
    const member = byUser.get(entry.slice(MEMBER_PREFIX.length))
    return member ? memberLabel(member) : entry
  }
  const statusOf = (entry: string) =>
    entry.startsWith(MEMBER_PREFIX) || looksLikeAddress(entry)
      ? entryStatus(planFor(openedAt, entry)[0], true)
      : entryStatus(undefined, false)
  // Why a chosen person will not be added, said before submit.
  const held = entries.flatMap((entry) => {
    const step = planFor(openedAt, entry)[0]
    return step && (step.kind === "skip" || step.kind === "refuse")
      ? [{ entry, detail: step.detail }]
      : []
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
    if (problem) return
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
              (result): BulkInviteOrganizationMembersResult => result,
              (error: unknown) => ({ error: errorMessage(error) }),
            )
        : undefined,
    ])
    setPending(false)
    setResults(additionResults({ plan, role, added, invited }))
  }

  if (results) {
    const hasLinks = results.some((one) => one.acceptLink)
    return (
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
    )
  }

  return (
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
      isDirty={entries.length > 0}
      footerNotice={notice}
      onSubmit={() => void submit()}
    >
      <div className="grid gap-4">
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
            accepts: (query) =>
              looksLikeAddress(query) &&
              !candidates.some(
                (one) => one.email?.toLowerCase() === query.toLowerCase(),
              ),
            label: (query) => (canInvite ? `Invite ${query}` : `Add ${query}`),
            onCreate: createEntries,
          }}
          renderChip={(entry) => {
            const status = statusOf(entry)
            return (
              <span className="inline-flex flex-wrap items-baseline gap-x-1.5">
                <span>{labelOf(entry)}</span>
                <span className={STATUS_INK[status.tone]}>· {status.word}</span>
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
          <ul aria-label="Will not be added" className="flex flex-col gap-1">
            {held.map((one) => (
              <li key={one.entry} className="text-caption">
                <span className="text-foreground">{labelOf(one.entry)}</span>:{" "}
                {one.detail}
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
      </div>
    </FormDialog>
  )
}
