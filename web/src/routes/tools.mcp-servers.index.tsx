import { createFileRoute, redirect } from "@tanstack/react-router"

export const Route = createFileRoute("/tools/mcp-servers/")({
  // The old path of the MCP servers list. The redirect keeps the query string
  // and leaves no history entry. A sign-in that began on this path may still
  // name it as where to return, so it has to keep landing.
  beforeLoad: ({ search }) => {
    throw redirect({ to: "/mcp-servers", search, replace: true })
  },
})
