import { createFileRoute, Outlet } from "@tanstack/react-router"

export const Route = createFileRoute("/remote")({
  component: Outlet,
})
