import { createFileRoute } from "@tanstack/react-router"

import { ImportHubPage } from "@/features/accountImport/ImportHubPage"

export const Route = createFileRoute("/import")({
  component: ImportHubPage,
  // Any member may open it, so someone who cannot import is told who can
  // rather than sent Home; the gateway refuses the import itself.
  staticData: { access: "anyone", hidesPricingAlarm: true },
})
