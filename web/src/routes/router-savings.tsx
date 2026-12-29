import { createFileRoute } from "@tanstack/react-router"

import { RouterSavingsView } from "@/features/routing/RouterSavingsView"

export const Route = createFileRoute("/router-savings")({
  component: RouterSavingsView,
})
