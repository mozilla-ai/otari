import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { canManage } from "@/features/organization/roles"
import { ProviderAccessControl } from "@/features/workspaces/access/ProviderAccessControl"
import { useOrganizationContext } from "@/shared/api/organizations"

export function OrganizationProviderAccessPage() {
  const context = useOrganizationContext()
  const canEdit = canManage(context.data)

  return (
    <PageStack>
      <PageIntro title="Model & provider access" />
      <ErrorBanner error={context.error} />
      {context.data && !canEdit ? (
        <InfoBanner>
          Model and provider access is set by an owner or admin of the
          organization.
        </InfoBanner>
      ) : null}
      {canEdit ? (
        <ProviderAccessControl
          scope={{
            kind: "organization",
            name: context.data?.organization.name ?? "your organization",
          }}
          canManage
        />
      ) : null}
    </PageStack>
  )
}
