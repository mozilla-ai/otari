import { useEffect, useRef, useState } from "react"
import type {
  BulkInviteOrganizationMembersResult,
  OrganizationMember,
  WorkspaceMemberRole,
} from "@/client"
import { CopyButton } from "@/design-system/actions/CopyButton"
import { errorMessage } from "@/design-system/feedback/errorMessage"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { MultiSelect } from "@/design-system/forms/MultiSelect"
import { RadioGroup } from "@/design-system/forms/RadioGroup"
import { TextArea } from "@/design-system/forms/TextArea"
import { Chip, type ChipTone } from "@/design-system/indicators/Chip"
import { memberLabel } from "@/features/organization/roles"
import {
  type AdditionResult,
  addableMembers,
  additionResults,
  addLabel,
  addressProblem,
  asWorkspaceRole,
  invitationRoleFor,
  planAdditions,
  RESULT_WORDS,
  resultTitle,
  WORKSPACE_ROLE_OPTIONS,
  workspaceNames,
} from "@/features/people/addPeople"
import { useBulkInviteOrganizationMembers } from "@/shared/api/organizations"
import { useAddWorkspaceMember } from "@/shared/api/workspaces"
import { parseAddresses } from "@/shared/helpers/addresses"
import { mailDelivers } from "@/shared/helpers/bootstrap"
import { absoluteDashboardLink } from "@/shared/helpers/dashboardLink"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDeployment } from "@/shared/hooks/useDeployment"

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
  const [picked, setPicked] = useState<string[]>([])
  const [emails, setEmails] = useState("")
  const [role, setRole] = useState<WorkspaceMemberRole>("member")
  const [isPending, setPending] = useState(false)
  // Checked on blur and on submit, never while typing; once shown it follows
  // the text, so fixing the address clears it.
  const [isChecked, setChecked] = useState(false)
  const [results, setResults] = useState<AdditionResult[]>()
  const addressesRef = useRef<HTMLDivElement>(null)
  // The field does not pass its blur on, so it is heard on the textarea
  // itself. Bound again whenever the form view mounts its textarea.
  useEffect(() => {
    const field = addressesRef.current?.querySelector("textarea")
    if (!isOpen || results || !field) return
    const check = () => {
      if (field.value.trim() !== "") setChecked(true)
    }
    field.addEventListener("blur", check)
    return () => field.removeEventListener("blur", check)
  }, [isOpen, results])

  const { memberships } = useSelectedWorkspace()
  const candidates = addableMembers(members, workspaceId)
  const addresses = parseAddresses(emails)
  const problem = addressProblem(addresses, picked.length)
  const shownProblem = isChecked ? problem : undefined

  const close = () => {
    onOpenChange(false)
    setPicked([])
    setEmails("")
    setRole("member")
    setChecked(false)
    setResults(undefined)
  }

  const submit = async () => {
    setChecked(true)
    if (problem) {
      if (addresses.length > 0) {
        addressesRef.current?.querySelector("textarea")?.focus()
      }
      return
    }
    const plan = planAdditions({
      addresses,
      pickedUserIds: picked,
      members,
      workspaceId,
      canInvite,
      now: Date.now(),
      names: workspaceNames(members, memberships),
    })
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

  const count = picked.length + addresses.length
  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) close()
        else onOpenChange(true)
      }}
      title={`Add people to ${workspaceName}`}
      description={
        canInvite
          ? mailDelivers(mail)
            ? "People already in the organization are added right away. Anyone else gets an email inviting them to join."
            : "People already in the organization are added right away. Anyone else is invited, and you get a link to share with them."
          : "People already in the organization are added right away."
      }
      submitLabel={addLabel(count)}
      isPending={isPending}
      isDirty={count > 0}
      onSubmit={() => void submit()}
    >
      <div className="flex flex-col gap-6">
        {candidates.length > 0 ? (
          <MultiSelect
            label="Organization members"
            options={candidates.map((member) => ({
              id: member.user_id ?? "",
              label: memberLabel(member),
              hint:
                member.email && member.email !== memberLabel(member)
                  ? member.email
                  : undefined,
            }))}
            value={picked}
            onChange={setPicked}
            searchPlaceholder="Search by name or email"
            countNoun={{ one: "person picked", other: "people picked" }}
            shouldReserveMessage={false}
          />
        ) : null}
        <div ref={addressesRef}>
          <TextArea
            label="Email addresses"
            value={emails}
            onChange={setEmails}
            placeholder="ana@example.com, li@example.com"
            rows={3}
            description={
              shownProblem
                ? undefined
                : canInvite
                  ? "Anyone, in the organization or not. Separate them with commas, spaces or new lines."
                  : "Separate them with commas, spaces or new lines. Only an organization owner or admin can invite someone who is not in the organization yet."
            }
            isInvalid={shownProblem !== undefined}
            errorMessage={shownProblem}
            shouldReserveMessage={false}
          />
        </div>
        <RadioGroup
          label="Workspace role"
          value={role}
          onChange={(value) => setRole(asWorkspaceRole(value) ?? "member")}
          options={WORKSPACE_ROLE_OPTIONS}
        />
      </div>
    </FormDialog>
  )
}
