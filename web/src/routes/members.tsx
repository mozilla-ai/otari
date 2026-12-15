import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/members")({
  // The retired workspace roster. People lists the selected workspace's
  // members, invitations and roles now, so a bookmark lands there. In
  // `beforeLoad`, so the dead path leaves no history entry.
  beforeLoad: () => {
    throw redirect({ to: "/people", replace: true })
  },
})
