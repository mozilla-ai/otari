import { useRouter } from "@tanstack/react-router"

// Opens `path` when this build has a page there, and is null otherwise: billing
// is the edition's page, and a panel rendered outside a router has none.
export function useRouteLink(path: string): (() => void) | null {
  const router = useRouter({ warn: false }) as ReturnType<
    typeof useRouter
  > | null
  if (!router) return null
  const routes = router.routesByPath as unknown as Record<string, unknown>
  if (!(path in routes)) return null
  return () => void router.navigate({ to: path as never })
}
