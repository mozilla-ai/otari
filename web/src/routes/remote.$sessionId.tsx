import { createFileRoute } from "@tanstack/react-router"

import { RemoteSessionPage } from "@/features/remote/RemoteSessionPage"

function SelectedSession() {
  const { sessionId } = Route.useParams()
  return <RemoteSessionPage sessionId={sessionId} />
}

export const Route = createFileRoute("/remote/$sessionId")({
  component: SelectedSession,
})
