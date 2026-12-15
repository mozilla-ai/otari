import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/members")({
  // People lists the selected workspace's members, invitations and roles, so a
  // bookmark to /members lands there. In `beforeLoad`, so the path leaves no
  // history entry.
  beforeLoad: () => {
    throw redirect({ to: "/people", replace: true })
  },
})
