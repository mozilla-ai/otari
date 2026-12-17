import { createFileRoute, redirect } from "@tanstack/react-router"

import { searchWithRememberedRange } from "@/features/observe/rememberedRange"
import { SessionsPage } from "@/features/traces/SessionsPage"
import type { DashboardSearch } from "@/shared/helpers/search"

export const Route = createFileRoute("/_overview/traces")({
  // Entering only: beforeLoad also runs for a search change on the open page,
  // which must keep the window it shows.
  beforeLoad: ({ search, cause }) => {
    if (cause !== "enter") return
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
