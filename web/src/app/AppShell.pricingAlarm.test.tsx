import { screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { AppShell } from "@/app/AppShell"
import { Provider } from "@/app/provider"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap, organizationContext } from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"

/**
 * Whether the shell mounts the pricing alarm at all, by route. What the alarm
 * shows, and when, is `PricingWarning.test.tsx`'s.
 */
vi.mock("@/features/models/PricingWarning", () => ({
  PricingWarning: () => <p>ALARM</p>,
}))

async function renderShell(hidesPricingAlarm?: boolean) {
  vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
    Response.json(organizationContext()),
  )
  return renderWithRouter(<p>PAGE</p>, {
    url: "/somewhere",
    staticData:
      hidesPricingAlarm === undefined ? undefined : { hidesPricingAlarm },
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap()}>
          <SelectedWorkspaceProvider>
            <AppShell />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
}

describe("the shell's pricing alarm", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("is mounted on a route that says nothing about it", async () => {
    await renderShell()
    expect(await screen.findByText("PAGE")).toBeInTheDocument()
    expect(screen.getByText("ALARM")).toBeInTheDocument()
  })

  it("stays off a route that owns the pricing story", async () => {
    await renderShell(true)
    expect(await screen.findByText("PAGE")).toBeInTheDocument()
    expect(screen.queryByText("ALARM")).not.toBeInTheDocument()
  })
})
