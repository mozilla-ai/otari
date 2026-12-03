import { Link } from "@tanstack/react-router"
import type { ReactNode } from "react"

import { useSurfaces } from "@/shared/hooks/useDeployment"

/**
 * A link to the organization's Guardrails page, or its words alone on a
 * deployment that does not serve the page, where the link would open the
 * shell's not-available panel.
 */
export function OrganizationGuardrailsLink({
  className,
  children,
}: {
  className: string
  children: ReactNode
}) {
  const isServed = useSurfaces()("organization_guardrails")
  return isServed ? (
    <Link to="/organization/guardrails" className={className}>
      {children}
    </Link>
  ) : (
    children
  )
}
