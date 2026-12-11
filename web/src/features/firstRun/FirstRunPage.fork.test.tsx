import { act, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"

import { mockGateway, renderWithGateway, WORKSPACE } from "@/tests/firstRun"
import { FirstRunPage } from "./FirstRunPage"

vi.mock("@/features/onboarding/setupTransition", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/features/onboarding/setupTransition")
  >()),
  useLandingTransition: (_face: unknown, landed: boolean) => landed,
}))

afterEach(() => {
  vi.restoreAllMocks()
  localStorage.clear()
})

// `otari setup` sends its approval tab back to the dashboard, which opens on
// the fork in a browser that never chose a source, while the CLI's test
// request is still on its way.
it("lands a request that arrives while the fork is showing", async () => {
  const gateway = mockGateway({ hosted: ["openai"], cliSetup: true })
  await renderWithGateway(
    <FirstRunPage
      workspaceId={WORKSPACE}
      hasProvider
      onFinish={vi.fn()}
      onOwnKeysLater={vi.fn()}
    />,
  )
  await screen.findByText("What will you use Otari for?")

  await act(async () => {
    gateway.setActivation({
      status: "activated",
      experience_eligible: false,
      dismissed: false,
      issued_key: null,
      latest_attempt: null,
      activation_attempt: {
        occurred_at: new Date().toISOString(),
        request_id: "r1",
        status: "success",
        model: "openai/gpt-4o-mini",
        latency_ms: 120,
        cost_usd: null,
      },
    })
  })

  expect(
    await screen.findByRole(
      "heading",
      { name: "It worked" },
      { timeout: 8_000 },
    ),
  ).toBeInTheDocument()
}, 15_000)
