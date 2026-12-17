import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/settings_/api-keys")({
  // oh-my-pi's `omp login otari` opens this path to find an API key. Open to
  // anyone, as API keys is: under /settings it would otherwise ask for the
  // operator, and the shell would send everyone else Home.
  staticData: { access: "anyone" },
  beforeLoad: ({ search }) => {
    throw redirect({ to: "/keys", search, replace: true })
  },
})
