import { INVITATIONS_PAGE_SIZE } from "@/features/organization/OrganizationInvitationsTable"
import { canManageWorkspace } from "@/features/organization/roles"
import { useMonth, usePeople } from "@/features/people/usePeople"
import { useTopModels } from "@/features/usage/useTopModels"
import {
  useOrganizationContext,
  useOrganizationInvitations,
} from "@/shared/api/organizations"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

/** What People opens on: the month's roster, and the invitations beside it. */
export default function PeopleReads() {
  const { window, now } = useMonth()
  const people = usePeople(window, now, { inSelectedWorkspace: true })
  const { selected } = useSelectedWorkspace()
  const context = useOrganizationContext().data
  useOrganizationInvitations(
    {
      skip: 0,
      limit: INVITATIONS_PAGE_SIZE,
      workspaceId: selected?.workspace_id ?? "",
    },
    canManageWorkspace(context, selected?.role) && selected !== null,
  )
  useTopModels({
    rows: people.rows.flatMap((person) =>
      person.spendRow ? [person.spendRow] : [],
    ),
    cut: "people",
    window,
    workspaceId: people.workspaceId ?? "",
  })
  return null
}
