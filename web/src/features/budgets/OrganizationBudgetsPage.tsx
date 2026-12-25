import { Navigate } from "@tanstack/react-router"
import type { OrganizationContext } from "@/client"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import {
  isNoOrganizationError,
  useOrganizationContext,
} from "@/shared/api/organizations"

import { OrganizationBudgetsCard } from "./OrganizationBudgetsCard"
import { SpendCeilingsCard } from "./SpendCeilingsCard"

// Reads only the `/organizations/me/` routes: `/budgets` and `/scoped-budgets`
// are operator-only.

export function OrganizationBudgetsPage({
  organization,
}: {
  organization: OrganizationContext
}) {
  return (
    <PageStack>
      {/* No action here, unlike every other page's intro: this page holds two
          collections, and each one's Add sits on its own section heading rather
          than competing for one slot that could only name one of them. */}
      <PageIntro title="Spend & budgets" />
      <OrganizationBudgetsCard />
      <SpendCeilingsCard
        organizationId={organization.organization.id}
        organizationName={organization.organization.name}
      />
    </PageStack>
  )
}

/**
 * The `/budgets` route: Spend & budgets for the organization the caller is in.
 *
 * Deployment authority is not asked. The route is an organization one, so
 * it opens to an owner or admin (`useRouteAccess`), and an operator wanting the
 * deployment's budgets has `/admin/budgets`.
 */
export function SpendAndBudgetsPage() {
  const organization = useOrganizationContext()

  // No organization means no budgets of its own; the index is where such a
  // caller is told how to get in.
  if (isNoOrganizationError(organization.error)) {
    return <Navigate to="/" replace />
  }
  if (organization.data) {
    return <OrganizationBudgetsPage organization={organization.data} />
  }
  if (organization.error) {
    return <ErrorBanner error={organization.error} />
  }
  return <PageLoading label="Loading spend and budgets…" />
}
