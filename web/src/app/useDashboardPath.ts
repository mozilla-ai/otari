import { useLocation, useRouter } from "@tanstack/react-router"

import { targetOf } from "@/app/nav/useNavVisibility"

/** A missing path has no dashboard destination, even under a known prefix. */
export function useDashboardPath() {
  const router = useRouter()
  const pathname = useLocation({ select: (location) => location.pathname })
  const { route, params } = targetOf(router, pathname)
  // Spelled as the route declares it, because the router ignores letter case
  // and the registry does not. An id keeps the case the address gave it.
  return (
    route?.replace(
      /\$(\w*)/g,
      (segment, name) => params[name || "_splat"] ?? segment,
    ) ?? ""
  )
}
