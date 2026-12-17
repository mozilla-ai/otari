import { createFileRoute, redirect } from "@tanstack/react-router"

import { ActivityPage } from "@/features/activity/ActivityPage"
import { searchWithRememberedRange } from "@/features/observe/rememberedRange"
import type { DashboardSearch } from "@/shared/helpers/search"

export const Route = createFileRoute("/_overview/requests")({
  // Before the page mounts, so it never renders (or fetches) the default window
  // and then moves to the remembered one.
  beforeLoad: ({ search }) => {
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
