import { createFileRoute } from "@tanstack/react-router"

import { OrganizationProviderAccessPage } from "@/features/organization/OrganizationProviderAccessPage"

export const Route = createFileRoute("/organization/provider-access")({
  component: OrganizationProviderAccessPage,
})
