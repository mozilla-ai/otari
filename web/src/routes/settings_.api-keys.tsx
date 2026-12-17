import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/settings_/api-keys")({
  // oh-my-pi's `omp login otari` opens this path to find an API key.
  beforeLoad: () => {
    throw redirect({ to: "/keys", replace: true })
  },
})
