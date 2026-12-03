import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/tools/guardrails")({
  // The workspace's guardrails are the Content moderation band of Guardrails.
  // A link to this path lands there, leaving no history entry.
  beforeLoad: () => {
    throw redirect({ to: "/guardrails", replace: true })
  },
})
