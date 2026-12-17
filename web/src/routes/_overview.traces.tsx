import { createFileRoute, redirect } from "@tanstack/react-router"

import { searchWithRememberedRange } from "@/features/observe/rememberedRange"
import { SessionsPage } from "@/features/traces/SessionsPage"
import type { DashboardSearch } from "@/shared/helpers/search"

export const Route = createFileRoute("/_overview/traces")({
  // Before the page mounts, so it never renders (or fetches) the default window
  // and then moves to the remembered one.
  beforeLoad: ({ search }) => {
    const next = searchWithRememberedRange(
      "sessions",
      search as DashboardSearch,
    )
    if (next) {
      throw redirect({ to: "/traces", search: next, replace: true })
    }
  },
  component: () => <SessionsPage embedded />,
})
