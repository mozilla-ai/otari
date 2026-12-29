import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/rules/")({
  // Guardrails shows every type as a band, so a `type` filter has nothing to
  // select and is dropped; the rest of the query travels. Leaves no history
  // entry.
  beforeLoad: ({ search }) => {
    const { type: _type, ...rest } = search
    throw redirect({ to: "/guardrails", search: rest, replace: true })
  },
})
