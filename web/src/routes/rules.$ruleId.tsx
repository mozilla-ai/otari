import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/rules/$ruleId")({
  // A guardrail's page is at /guardrails/$id under the same id, so only the
  // address is rewritten.
  beforeLoad: ({ params, search }) => {
    throw redirect({
      to: "/guardrails/$id",
      params: { id: params.ruleId },
      search,
      replace: true,
    })
  },
})
