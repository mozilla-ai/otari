import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { useRouter } from "@tanstack/react-router"
import { act, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { PostSignInGate } from "@/app/overlayPostSignInGate"
import {
  resetFirstRunShown,
  wasFirstRunShownThisLoad,
} from "@/features/firstRun/shownThisLoad"
import { WELCOME_ANSWERED_KEY } from "@/features/welcome/welcomeAnswer"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  type GatewayOptions,
  mockGateway,
  renderWithGateway,
  setNarrowWindow,
  WORKSPACE,
} from "@/tests/firstRun"
import { bootstrap, workspaceActivation } from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"

// The wave between the send step and "It worked" has tests of its own
// (setupTransition.test.ts); the faces swap at once here.
vi.mock("@/features/onboarding/setupTransition", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/features/onboarding/setupTransition")
  >()),
  useLandingTransition: (_face: unknown, landed: boolean) => landed,
}))

const WELCOME = "Welcome to Otari"
const FORK = "What will you use Otari for?"
const JOINING = "You're joining Default workspace"

const dashboardMounted = vi.fn()

/** Records that the gate rendered its children, however briefly. */
function Dashboard() {
  dashboardMounted()
  return <p>DASHBOARD</p>
}

async function renderGate(options: GatewayOptions = {}, url = "/") {
  const gateway = mockGateway(options)
  const rendered = await renderWithGateway(
    <PostSignInGate>
      <Dashboard />
    </PostSignInGate>,
    { url },
  )
  return Object.assign(gateway, { queryClient: rendered.queryClient })
}

/** Long enough for every read the decision makes to have answered. */
async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 80))
  })
}

beforeEach(() => {
  dashboardMounted.mockClear()
  setNarrowWindow(false)
})

afterEach(() => {
  resetFirstRunShown()
  vi.restoreAllMocks()
  localStorage.clear()
  sessionStorage.clear()
})

describe("PostSignInGate, the operator", () => {
  it("renders the dashboard while it decides, then the welcome in its place", async () => {
    await renderGate()

    expect(dashboardMounted).toHaveBeenCalled()
    expect(
      await screen.findByRole("heading", { name: WELCOME }),
    ).toBeInTheDocument()
    expect(screen.queryByText("DASHBOARD")).not.toBeInTheDocument()
  })

  it("starts at the fork when the gateway already has a provider and nothing has been sent", async () => {
    await renderGate({ hosted: ["openai"] })

    expect(
      await screen.findByRole("heading", { name: FORK }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("heading", { name: WELCOME }),
    ).not.toBeInTheDocument()
  })

  it("is offered the fork to a browser that has been through it, once a provider exists", async () => {
    // Someone who left the provider key for later and added one on Activity.
    localStorage.setItem(WELCOME_ANSWERED_KEY, "own-keys")
    await renderGate({ hosted: ["openai"] })

    expect(
      await screen.findByRole("heading", { name: FORK }),
    ).toBeInTheDocument()
  })

  it.each([
    [
      "this browser has been through it and no provider exists",
      { answered: true },
    ],
    ["no key can be stored", { options: { canStoreKey: false } }],
    [
      "the guide is off, dismissed or done for the workspace",
      {
        options: {
          hosted: ["openai"],
          activation: workspaceActivation({ experience_eligible: false }),
        },
      },
    ],
    [
      "a provider serves and the gateway lists no model",
      { options: { hosted: ["openai"], models: [] } },
    ],
    ["the page is not Activity or Traces", { url: "/keys" }],
    [
      "another workspace in the organization has served a request",
      { options: { hosted: ["openai"], otherRequests: 3 } },
    ],
    [
      "the organization's request count cannot be read",
      { options: { hosted: ["openai"], usageCountStatus: 500 } },
    ],
  ])("keeps the dashboard when %s", async (_case, setup) => {
    const { answered, options, url } = setup as {
      answered?: boolean
      options?: GatewayOptions
      url?: string
    }
    if (answered) localStorage.setItem(WELCOME_ANSWERED_KEY, "e2e")
    const gateway = await renderGate(options, url)

    await waitFor(() =>
      expect(gateway.calls).toContain("GET /organizations/me"),
    )
    await settle()

    expect(screen.getByText("DASHBOARD")).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: WELCOME })).toBeNull()
    expect(screen.queryByRole("heading", { name: FORK })).toBeNull()
  })

  it("stays open when the provider it adds ends the reason it opened", async () => {
    const user = userEvent.setup()
    await renderGate()
    await user.click(await screen.findByRole("button", { name: "Continue" }))
    await user.click(
      await screen.findByRole("button", { name: "No, I'll bring my own keys" }),
    )
    await user.type(await screen.findByLabelText("API key"), "local-key")
    await user.click(screen.getByRole("button", { name: "Add provider" }))

    expect(
      await screen.findByRole("heading", { name: FORK }),
    ).toBeInTheDocument()
    expect(screen.queryByText("DASHBOARD")).not.toBeInTheDocument()
  })

  it("stays open when the address moves to one the dashboard has no page for", async () => {
    mockGateway()
    function Wander() {
      const router = useRouter()
      return (
        <button
          type="button"
          onClick={() => router.history.push("/no-such-page")}
        >
          Wander
        </button>
      )
    }
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    await renderWithRouter(<p>ROUTE</p>, {
      shell: (
        <QueryClientProvider client={client}>
          <DeploymentProvider value={bootstrap({ platform_connect: true })}>
            <SelectedWorkspaceProvider>
              <Wander />
              <PostSignInGate>
                <Dashboard />
              </PostSignInGate>
            </SelectedWorkspaceProvider>
          </DeploymentProvider>
        </QueryClientProvider>
      ),
    })
    expect(
      await screen.findByRole("heading", { name: WELCOME }),
    ).toBeInTheDocument()

    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Wander" }))
    await settle()

    expect(screen.getByRole("heading", { name: WELCOME })).toBeInTheDocument()
    expect(screen.queryByText("DASHBOARD")).not.toBeInTheDocument()
  })
})

describe("PostSignInGate, skipping", () => {
  it("hands the dashboard back from the own-key step and records the choice", async () => {
    const user = userEvent.setup()
    const gateway = await renderGate()
    await user.click(await screen.findByRole("button", { name: "Continue" }))
    await user.click(
      await screen.findByRole("button", { name: "No, I'll bring my own keys" }),
    )

    await user.click(
      await screen.findByRole("button", { name: "I'll do this later" }),
    )

    expect(await screen.findByText("DASHBOARD")).toBeInTheDocument()
    expect(localStorage.getItem(WELCOME_ANSWERED_KEY)).toBe("own-keys")
    // Nothing was added, so Activity still has its way to add a provider.
    expect(gateway.calls).not.toContain("POST /hosted-providers")
    expect(gateway.calls).not.toContain(
      `POST /workspaces/${WORKSPACE}/activation/dismiss`,
    )
  })

  it("retires the guide from the fork and hands the dashboard back", async () => {
    const user = userEvent.setup()
    const gateway = await renderGate({ hosted: ["openai"] })

    await user.click(
      await screen.findByRole("button", { name: "I'll do this later" }),
    )

    expect(await screen.findByText("DASHBOARD")).toBeInTheDocument()
    expect(gateway.calls).toContain(
      `POST /workspaces/${WORKSPACE}/activation/dismiss`,
    )
    expect(localStorage.getItem(WELCOME_ANSWERED_KEY)).not.toBeNull()
  })
})

describe("PostSignInGate, an owner or admin who is not the operator", () => {
  const owner: GatewayOptions = { role: "owner", operator: false }

  it.each([
    ["they were added to", owner],
    ["they were not added to", { ...owner, isInherited: true }],
  ])(
    "starts at the fork in a workspace %s, with nothing to name or connect",
    async (_case, options) => {
      await renderGate(options)

      expect(
        await screen.findByRole("heading", { name: FORK }),
      ).toBeInTheDocument()
      expect(screen.queryByRole("heading", { name: JOINING })).toBeNull()
      expect(screen.queryByRole("heading", { name: WELCOME })).toBeNull()
      expect(
        screen.getByRole("img", { name: "Step 1 of 2" }),
      ).toBeInTheDocument()
      expect(screen.queryByRole("button", { name: "Back" })).toBeNull()
    },
  )

  it.each([
    ["the workspace has served a request", { ...owner, requests: 2 }],
    [
      "the guide was dismissed or is off",
      {
        ...owner,
        activation: workspaceActivation({ experience_eligible: false }),
      },
    ],
    ["the workspace has no model", { ...owner, models: [] }],
    [
      "another workspace in the organization has served a request",
      { ...owner, otherRequests: 3 },
    ],
  ])("keeps the dashboard when %s", async (_case, options) => {
    const gateway = await renderGate(options)

    await waitFor(() =>
      expect(gateway.calls).toContain("GET /organizations/me"),
    )
    await settle()

    expect(screen.getByText("DASHBOARD")).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: FORK })).toBeNull()
  })
})

describe("PostSignInGate, someone added to a workspace", () => {
  const member: GatewayOptions = { role: "member", operator: false }

  it("keeps the dashboard when another of their workspaces has served a request", async () => {
    const gateway = await renderGate({ ...member, otherRequests: 3 })

    await waitFor(() =>
      expect(gateway.calls).toContain("GET /organizations/me"),
    )
    await settle()

    expect(screen.getByText("DASHBOARD")).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: JOINING })).toBeNull()
  })

  it("opens on whose workspace it is", async () => {
    await renderGate(member)

    expect(
      await screen.findByRole("heading", { name: JOINING }),
    ).toBeInTheDocument()
    expect(
      screen.getByText("An admin of this gateway added you as a member."),
    ).toBeInTheDocument()
  })

  it.each([
    ["the workspace has served a request", { ...member, requests: 3 }],
    ["they only view the workspace", { ...member, role: "viewer" as const }],
    [
      "the guide is off for them",
      {
        ...member,
        activation: workspaceActivation({ experience_eligible: false }),
      },
    ],
    ["the workspace has no model for them", { ...member, models: [] }],
  ])("keeps the dashboard when %s", async (_case, options) => {
    const gateway = await renderGate(options)

    await waitFor(() =>
      expect(gateway.calls).toContain("GET /organizations/me"),
    )
    await settle()

    expect(screen.getByText("DASHBOARD")).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: JOINING })).toBeNull()
  })

  it("goes to the fork and shows three dots to the end", async () => {
    const user = userEvent.setup()
    await renderGate(member)

    await user.click(await screen.findByRole("button", { name: "Continue" }))

    expect(
      await screen.findByRole("heading", { name: FORK }),
    ).toBeInTheDocument()
    expect(screen.getByRole("img", { name: "Step 2 of 3" })).toBeInTheDocument()
  })

  it("lands on It worked once the workspace has the member's own request", async () => {
    const user = userEvent.setup()
    const gateway = await renderGate(member)
    await user.click(await screen.findByRole("button", { name: "Continue" }))
    await user.click(await screen.findByText("Use Otari in my product"))
    await screen.findByRole("heading", {
      name: "Make your first call with your API key",
    })

    gateway.setActivation(
      workspaceActivation({
        status: "activated",
        experience_eligible: false,
        activation_attempt: {
          occurred_at: new Date().toISOString(),
          request_id: "r1",
          status: "success",
          model: "openai/gpt-4o-mini",
          latency_ms: 120,
          cost_usd: 0.00002,
        },
      }),
    )

    expect(
      await screen.findByRole(
        "heading",
        { name: "It worked" },
        { timeout: 8_000 },
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("img", { name: "All 3 steps done" }),
    ).toBeInTheDocument()
  }, 15_000)
})

describe("PostSignInGate, a narrow window", () => {
  it("never shows a command, and offers a computer or the Playground", async () => {
    setNarrowWindow(true)
    await renderGate({ hosted: ["openai"] })

    expect(
      await screen.findByRole("heading", {
        name: "Your next step needs a computer",
      }),
    ).toBeInTheDocument()
    expect(
      screen.getByText("Chat with this gateway's models now."),
    ).toBeInTheDocument()
    expect(screen.queryByRole("region", { name: "Command" })).toBeNull()
    expect(screen.queryByText(/OTARI_API_KEY/)).toBeNull()
    expect(screen.queryByText(/curl /)).toBeNull()
    expect(screen.getByRole("img", { name: "Step 3 of 3" })).toBeInTheDocument()
    expect(screen.queryByText("What will you use Otari for?")).toBeNull()
  })

  it("leaves for now without retiring anything, and stays out of the way for the session", async () => {
    setNarrowWindow(true)
    const user = userEvent.setup()
    const gateway = await renderGate({ hosted: ["openai"] })

    await user.click(
      await screen.findByRole("button", { name: "I'll do this later" }),
    )

    expect(await screen.findByText("DASHBOARD")).toBeInTheDocument()
    expect(gateway.calls).not.toContain(
      `POST /workspaces/${WORKSPACE}/activation/dismiss`,
    )
    // Not remembered for good: the computer this is continued on is another
    // browser, and this one asks again next session.
    expect(localStorage.getItem(WELCOME_ANSWERED_KEY)).toBeNull()
    await settle()
    expect(screen.getByText("DASHBOARD")).toBeInTheDocument()
  })
})

describe("PostSignInGate, opening again", () => {
  it("offers the page once a provider is added after the key was left for later", async () => {
    const user = userEvent.setup()
    const gateway = await renderGate()
    await user.click(await screen.findByRole("button", { name: "Continue" }))
    await user.click(
      await screen.findByRole("button", { name: "No, I'll bring my own keys" }),
    )
    await user.click(
      await screen.findByRole("button", { name: "I'll do this later" }),
    )
    expect(await screen.findByText("DASHBOARD")).toBeInTheDocument()
    await settle()
    expect(screen.getByText("DASHBOARD")).toBeInTheDocument()

    // Hosted providers adds one, with no reload of the shell.
    gateway.addProvider()
    await act(async () => {
      await gateway.queryClient.invalidateQueries()
    })

    expect(
      await screen.findByRole("heading", { name: FORK }),
    ).toBeInTheDocument()
  })

  it("does not offer it again while nothing it was closed for has changed", async () => {
    const user = userEvent.setup()
    const gateway = await renderGate({ hosted: ["openai"] })
    await user.click(
      await screen.findByRole("button", { name: "I'll do this later" }),
    )
    expect(await screen.findByText("DASHBOARD")).toBeInTheDocument()

    await act(async () => {
      await gateway.queryClient.invalidateQueries()
    })
    await settle()

    expect(screen.getByText("DASHBOARD")).toBeInTheDocument()
    expect(screen.queryByRole("heading", { name: FORK })).toBeNull()
  })

  it("marks the load as one that showed the first run", async () => {
    expect(wasFirstRunShownThisLoad()).toBe(false)
    await renderGate()
    await screen.findByRole("heading", { name: WELCOME })

    expect(wasFirstRunShownThisLoad()).toBe(true)
  })
})

describe("PostSignInGate, a member on a phone who comes back", () => {
  it("has no Back button where the joining step would not show", async () => {
    setNarrowWindow(true)
    localStorage.setItem(`otari.firstRequest.phone.seen.${WORKSPACE}`, "1")
    await renderGate({ role: "member", operator: false })

    await screen.findByText(/Welcome back/)

    expect(screen.queryByRole("button", { name: "Back" })).toBeNull()
  })
})
