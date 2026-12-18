import { createFileRoute, redirect } from "@tanstack/react-router"

import { ActivityPage } from "@/features/activity/ActivityPage"
import { searchWithRememberedRange } from "@/features/observe/rememberedRange"
import type { DashboardSearch } from "@/shared/helpers/search"

export const Route = createFileRoute("/_overview/requests")({
  // Entering only: beforeLoad also runs for a search change on the open page,
  // which must keep the window it shows.
  beforeLoad: ({ search, cause }) => {
    if (cause !== "enter") return
    const next = searchWithRememberedRange(
      "requests",
      search as DashboardSearch,
    )
    if (next) {
      throw redirect({ to: "/requests", search: next, replace: true })
    }
  },
  component: () => <ActivityPage embedded />,
})
