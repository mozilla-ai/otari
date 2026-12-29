import type { ReactNode } from "react"

import { PublicCatalogBar } from "@/features/models/PublicCatalogBar"

/** The bar and the page column every signed-out catalog page sits in. */
export function PublicCatalogShell({
  current,
  children,
}: {
  current: "models" | "providers" | null
  children: ReactNode
}) {
  return (
    <div className="flex min-h-full flex-col">
      <PublicCatalogBar current={current} />
      <main className="@container w-full">
        <div className="otari-page otari-gutter otari-stack py-5 md:py-6">
          {children}
        </div>
      </main>
    </div>
  )
}
