import { createFileRoute, redirect } from "@tanstack/react-router"

import { DashboardPage } from "@/features/activityDashboard/DashboardPage"
import { searchWithRememberedPeriod } from "@/features/home/rememberedPeriod"
import type { DashboardSearch } from "@/shared/helpers/search"

export const Route = createFileRoute("/_overview/")({
  // Entering only: beforeLoad also runs for a search change on the open page,
  // which must keep the window it shows.
  beforeLoad: ({ search, cause }) => {
    if (cause !== "enter") return
    const next = searchWithRememberedPeriod(search as DashboardSearch)
    if (next) {
      throw redirect({ to: "/", search: next, replace: true })
    }
  },
  component: DashboardPage,
})
