import { createFileRoute, useLocation } from "@tanstack/react-router"

import { rendersAheadOfRouter } from "@/features/auth/publicAuthPaths"
import { NotFoundPage } from "@/features/notFound/NotFoundPage"

export const Route = createFileRoute("/$")({
  component: UnmatchedRoute,
})

function UnmatchedRoute() {
  const { pathname } = useLocation()
  // An emailed link opened in a signed-in tab can reach both the router
  // and DeploymentRoot. Only DeploymentRoot should render it.
  return rendersAheadOfRouter(pathname) ? null : (
    <NotFoundPage path={pathname} />
  )
}
