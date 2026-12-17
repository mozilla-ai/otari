import { createFileRoute } from "@tanstack/react-router"

import { RemotePage } from "@/features/remote/RemotePage"

export const Route = createFileRoute("/remote/")({
  component: RemotePage,
})
