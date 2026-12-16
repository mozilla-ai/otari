import { useLocation, useRouter } from "@tanstack/react-router"

import { targetOf } from "@/app/nav/useNavVisibility"

/** A missing path has no dashboard destination, even under a known prefix. */
export function useDashboardPath() {
  const router = useRouter()
  const pathname = useLocation({ select: (location) => location.pathname })
  return targetOf(router, pathname).route === undefined ? "" : pathname
}
