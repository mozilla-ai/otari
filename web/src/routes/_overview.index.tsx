import { createFileRoute, redirect } from "@tanstack/react-router"

import { Home } from "@/features/home/Home"
import { searchWithRememberedPeriod } from "@/features/home/rememberedPeriod"
import type { DashboardSearch } from "@/shared/helpers/search"

export const Route = createFileRoute("/_overview/")({
  // Before the page mounts, so it never renders (or fetches) the default period
  // and then moves to the remembered one.
  beforeLoad: ({ search }) => {
    const next = searchWithRememberedPeriod(search as DashboardSearch)
    if (next) {
      throw redirect({ to: "/", search: next, replace: true })
    }
  },
  component: Home,
})
