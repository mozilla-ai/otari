import { createFileRoute } from "@tanstack/react-router"

import { PersonPage } from "@/features/people/PersonPage"

function SelectedPerson() {
  const { personId } = Route.useParams()
  // Keyed so another person's page starts unread rather than showing the last
  // person's figures while its own reads land.
  return <PersonPage key={personId} personId={personId} />
}

export const Route = createFileRoute("/people/$personId")({
  component: SelectedPerson,
})
