import { createFileRoute, redirect, useLocation } from "@tanstack/react-router"

import { rendersAheadOfRouter } from "@/features/auth/publicAuthPaths"
import { NotFoundPage } from "@/features/notFound/NotFoundPage"
import { publicProvidersPath } from "@/features/providers/publicProviders"

export const Route = createFileRoute("/$")({
  // The public providers pages are served to guests only, so a reader who signs
  // in on one has no page of theirs at that address.
  beforeLoad: ({ location }) => {
    if (publicProvidersPath(location.pathname)) {
      throw redirect({ to: "/", replace: true })
    }
  },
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
