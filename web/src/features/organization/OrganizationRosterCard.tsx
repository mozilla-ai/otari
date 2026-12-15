import { Card } from "@heroui/react"

import type { OrganizationMember } from "@/client"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { MemberIdentityCell } from "@/features/organization/MemberIdentityCell"
import { MembershipStatusChip } from "@/features/organization/MembershipStatusChip"
import { memberRowKey, membershipLabel } from "@/features/organization/roles"

export function OrganizationRosterCard({
  members,
  isLoading,
  organizationName,
}: {
  members: OrganizationMember[]
  isLoading: boolean
  organizationName: string | undefined
}) {
  const columns: DataTableColumn<OrganizationMember>[] = [
    {
      id: "member",
      header: "Member",
      isRowHeader: true,
      cell: (member) => <MemberIdentityCell member={member} />,
    },
    {
      id: "role",
      header: "Role",
      cell: (member) => (
        <span className="text-body">{membershipLabel(member.role)}</span>
      ),
    },
    {
      id: "status",
      header: "Status",
      cell: (member) => <MembershipStatusChip status={member.status} />,
    },
  ]

  return (
    <section className="flex flex-col gap-2">
      <h2 className="text-title">Organization members</h2>
      <p className="text-sm text-muted">
        Everyone in {organizationName ?? "this organization"} and the role they
        hold in it. Roles are set by an owner or admin, and a workspace's
        members are always a subset of this list.
      </p>
      <Card>
        <Card.Content className="p-0">
          <DataTable
            ariaLabel="Organization members"
            mobileLayout="cards"
            columns={columns}
            rows={members}
            getRowKey={memberRowKey}
            isLoading={isLoading}
            // Says nothing about the organization: an empty table is also what a
            // failed read leaves behind, and the page's banner is the only thing
            // that knows which happened.
            emptyContent="No members to show."
          />
        </Card.Content>
      </Card>
    </section>
  )
}
