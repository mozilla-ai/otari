import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { ApiError, apiFetch } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { ThemeProvider } from "@/shared/hooks/useTheme"
import { bootstrap } from "@/tests/fixtures"
import { routeLocation } from "@/tests/location"
import { AppAuthorizationPage } from "./AppAuthorizationPage"

vi.mock("@/shared/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/shared/api/client")>()
  return { ...actual, apiFetch: vi.fn() }
})

const realLocation = window.location
const assign = vi.fn()
const request = new URLSearchParams({
  client_id: "thunderbolt",
  redirect_uri: "http://localhost:5199/oauth/otari",
  response_type: "code",
  state: "state-nonce",
  code_challenge: "pkce-challenge",
  code_challenge_method: "S256",
})

function renderPage(
  workspaces = [{ id: "workspace-one", name: "Personal" }],
  appError?: Error,
  app: {
    name: string
    verified: boolean
    spend_limits?: boolean
    credential?: "api_key" | "access_token"
    scopes?: string[]
    redirect_uri?: string
  } = {
    name: "Thunderbolt",
    verified: true,
  },
  hasOrganization = true,
) {
  vi.mocked(apiFetch).mockImplementation(async (path) => {
    if (appError) throw appError
    if (path.startsWith("/oauth/apps/workspaces"))
      return { data: [...workspaces], count: workspaces.length }
    if (path === "/organizations/me" && !hasOrganization)
      throw new ApiError(404, "Organization not found")
    if (path === "/organizations/me")
      return {
        organization: { id: "org-one", name: "Acme" },
        role: "member",
        deployment_operator: false,
      }
    if (path === "/oauth/apps/authorize")
      return {
        redirect_uri:
          "http://localhost:5199/oauth/otari?code=grant&state=state-nonce",
      }
    return {
      spend_limits: true,
      credential: "api_key",
      issuer: "https://auth.otari.example",
      scopes: ["inference:run"],
      redirect_uri: "http://localhost:5199/oauth/otari",
      ...app,
    }
  })
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  })
  const view = render(
    <QueryClientProvider client={client}>
      <DeploymentProvider value={bootstrap()}>
        <ThemeProvider>
          <AppAuthorizationPage />
        </ThemeProvider>
      </DeploymentProvider>
    </QueryClientProvider>,
  )
  return { ...view, client }
}

beforeEach(() => {
  vi.clearAllMocks()
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      ...realLocation,
      ...routeLocation(`/oauth/authorize?${request}`),
      assign,
    },
  })
})
afterEach(() => {
  Object.defineProperty(window, "location", {
    configurable: true,
    value: realLocation,
  })
  vi.restoreAllMocks()
})

it("shows the app, permission boundaries and the sole workspace before explicit approval", async () => {
  renderPage()
  expect(
    await screen.findByRole("heading", { name: "Connect Thunderbolt" }),
  ).toBeVisible()
  expect(await screen.findByText("Personal")).toBeVisible()
  // Match the shared sign-in shell placement; jsdom cannot measure its vertical offset.
  expect(screen.getByRole("main")).toHaveClass("items-center", "md:pt-15")
  expect(screen.getByRole("main")).not.toHaveClass("justify-center")
  expect(screen.getByText(/Requests count toward your budgets/)).toBeVisible()
  expect(screen.queryByText(/Your limits stay in place/)).toBeNull()
  expect(screen.getByText(/Revoke anytime from API keys/)).toBeVisible()
  expect(assign).not.toHaveBeenCalled()
  // No suggested limit: the field starts empty ("No limit") and approval sets none.
  const noLimit = screen.getByRole("textbox", { name: "Spending limit (USD)" })
  expect(noLimit).toHaveValue("")
  expect(noLimit).toHaveAttribute("placeholder", "No limit")
  await userEvent.click(screen.getByRole("button", { name: "Allow access" }))
  await waitFor(() =>
    expect(assign).toHaveBeenCalledWith(expect.stringContaining("?code=grant")),
  )
  const call = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  expect(JSON.parse(String(call?.[1]?.body))).toEqual({
    ...Object.fromEntries(request),
    workspace_id: "workspace-one",
    scopes: ["inference:run"],
    expiration: "never",
  })
  expect(JSON.parse(String(call?.[1]?.body))).not.toHaveProperty("limit")
})

it("names the sole workspace in the subtitle and shows no workspace card", async () => {
  renderPage()
  const name = await screen.findByText("Personal")
  expect(name).toHaveClass("text-foreground")
  expect(name.parentElement).toHaveTextContent(
    "Thunderbolt wants to use Personal.",
  )
  expect(screen.queryByText("Workspace")).not.toBeInTheDocument()
  expect(screen.queryByRole("combobox")).not.toBeInTheDocument()
})

it("asks which workspace when there are several", async () => {
  renderPage([
    { id: "one", name: "Personal" },
    { id: "two", name: "Research" },
  ])
  expect(
    await screen.findByText("Thunderbolt wants to use one of your workspaces."),
  ).toBeVisible()
  expect(screen.getByRole("combobox", { name: "Workspace" })).toBeVisible()
})

it("shows where the grant returns to, without the scheme for a loopback address", async () => {
  renderPage()
  const origin = await screen.findByText("localhost:5199")
  expect(origin).toHaveClass("text-mono-caption")
  expect(origin.parentElement).toHaveTextContent(
    "Revoke anytime from API keys · Returns to localhost:5199",
  )
})

it("keeps the full origin for a callback that is not loopback", async () => {
  renderPage(undefined, undefined, {
    name: "Thunderbolt",
    verified: true,
    redirect_uri: "https://app.example.com/oauth/otari",
  })
  expect(await screen.findByText("https://app.example.com")).toHaveClass(
    "text-mono-caption",
  )
})

it("starts from the limit and expiry the app suggests and sends what the person approves", async () => {
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      ...realLocation,
      ...routeLocation(
        `/oauth/authorize?${request}&limit=12.50&expiration=7-days`,
      ),
      assign,
    },
  })
  renderPage()
  const limit = await screen.findByRole("textbox", {
    name: "Spending limit (USD)",
  })
  expect(limit).toHaveValue("12.50")
  await userEvent.clear(limit)
  await userEvent.type(limit, "5")
  await userEvent.click(screen.getByRole("button", { name: "Allow access" }))
  await waitFor(() => expect(assign).toHaveBeenCalled())
  const call = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({
    limit: "5",
    expiration: "7-days",
  })
})

it("does not approve a spending limit the server would refuse", async () => {
  renderPage()
  const limit = await screen.findByRole("textbox", {
    name: "Spending limit (USD)",
  })
  await userEvent.type(limit, "12.345")
  expect(screen.getByRole("button", { name: "Allow access" })).toBeDisabled()
  await userEvent.clear(limit)
  expect(screen.getByRole("button", { name: "Allow access" })).toBeEnabled()
})

it("warns that a site connecting without registration is unverified", async () => {
  renderPage(undefined, undefined, {
    name: "someone.github.io",
    verified: false,
  })
  expect(
    await screen.findByRole("heading", {
      name: "Connect someone.github.io",
    }),
  ).toBeVisible()
  expect(
    await screen.findByText(/Otari has not verified this site/),
  ).toBeVisible()
})

it("offers no spending limit where budgets are not enforced", async () => {
  renderPage(undefined, undefined, {
    name: "Thunderbolt",
    verified: true,
    spend_limits: false,
  })
  await screen.findByText("Key expires")
  expect(
    screen.queryByRole("textbox", { name: "Spending limit (USD)" }),
  ).toBeNull()
  expect(screen.getByText("Key expires")).toBeVisible()
})

it("does not warn about a registered app", async () => {
  renderPage()
  await screen.findByText("Key expires")
  expect(screen.queryByText(/Otari has not verified/)).toBeNull()
})

it("requires a workspace choice when more than one is available", async () => {
  renderPage([
    { id: "one", name: "Personal" },
    { id: "two", name: "Research" },
  ])
  const button = await screen.findByRole("button", { name: "Allow access" })
  expect(button).toBeDisabled()
  await userEvent.type(
    screen.getByRole("combobox", { name: "Workspace" }),
    "Research",
  )
  await userEvent.click(await screen.findByRole("option", { name: "Research" }))
  expect(button).toBeEnabled()
  await userEvent.click(button)
  await waitFor(() => expect(assign).toHaveBeenCalled())
  const call = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  expect(JSON.parse(String(call?.[1]?.body)).workspace_id).toBe("two")
})

it.each([
  { name: "none remain", remaining: [] },
  {
    name: "other choices remain",
    remaining: [
      { id: "three", name: "Engineering" },
      { id: "four", name: "Design" },
    ],
  },
])("clears an unavailable workspace when $name", async ({ remaining }) => {
  const workspaces = [
    { id: "one", name: "Personal" },
    { id: "two", name: "Research" },
  ]
  const { client } = renderPage(workspaces)
  const user = userEvent.setup()
  await user.type(
    await screen.findByRole("combobox", { name: "Workspace" }),
    "Research",
  )
  await user.click(await screen.findByRole("option", { name: "Research" }))
  await waitFor(() =>
    expect(screen.getByRole("button", { name: "Allow access" })).toBeEnabled(),
  )
  await user.tab()

  workspaces.splice(0, workspaces.length, ...remaining)
  await act(async () => {
    await client.invalidateQueries()
  })

  await waitFor(() =>
    expect(screen.getByRole("button", { name: "Allow access" })).toBeDisabled(),
  )
  expect(screen.queryByDisplayValue("Research")).not.toBeInTheDocument()
  expect(assign).not.toHaveBeenCalled()
})

it("replaces a removed selection with the current sole workspace", async () => {
  const workspaces = [
    { id: "one", name: "Personal" },
    { id: "two", name: "Research" },
  ]
  const { client } = renderPage(workspaces)
  const user = userEvent.setup()
  await user.type(
    await screen.findByRole("combobox", { name: "Workspace" }),
    "Research",
  )
  await user.click(await screen.findByRole("option", { name: "Research" }))
  await waitFor(() =>
    expect(screen.getByRole("button", { name: "Allow access" })).toBeEnabled(),
  )

  workspaces.splice(0, workspaces.length, { id: "one", name: "Personal" })
  await act(async () => {
    await client.invalidateQueries()
  })

  expect((await screen.findByText("Personal")).parentElement).toHaveTextContent(
    "Thunderbolt wants to use Personal.",
  )
  expect(screen.queryByText("Research")).not.toBeInTheDocument()
  await user.click(screen.getByRole("button", { name: "Allow access" }))
  await waitFor(() => expect(assign).toHaveBeenCalled())
  const approval = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  expect(JSON.parse(String(approval?.[1]?.body)).workspace_id).toBe("one")
})

it("explains missing workspace access and prevents approval", async () => {
  renderPage([])
  expect(
    await screen.findByText(/You don’t have a workspace to connect/),
  ).toBeVisible()
  expect(screen.getByRole("button", { name: "Allow access" })).toBeDisabled()
})

it("cancels back to the verified callback without issuing a grant", async () => {
  renderPage()
  await userEvent.click(await screen.findByRole("button", { name: "Cancel" }))
  expect(assign).toHaveBeenCalledWith(
    "http://localhost:5199/oauth/otari?error=access_denied&state=state-nonce&iss=https%3A%2F%2Fauth.otari.example",
  )
  expect(
    vi
      .mocked(apiFetch)
      .mock.calls.some(([path]) => path === "/oauth/apps/authorize"),
  ).toBe(false)
})

it("never offers approval or a redirect when the app cannot be verified", async () => {
  renderPage(undefined, new Error("Unknown app"))
  expect(await screen.findByRole("alert")).toHaveTextContent("Unknown app")
  expect(
    screen.queryByRole("button", { name: "Allow access" }),
  ).not.toBeInTheDocument()
  expect(
    screen.queryByRole("button", { name: "Cancel" }),
  ).not.toBeInTheDocument()
  expect(assign).not.toHaveBeenCalled()
})

it("keeps consent open and displays an authorization failure", async () => {
  renderPage()
  const button = await screen.findByRole("button", { name: "Allow access" })
  vi.mocked(apiFetch).mockRejectedValue(new Error("Workspace access denied"))
  await userEvent.click(button)
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Workspace access denied",
  )
  expect(button).toBeEnabled()
  expect(assign).not.toHaveBeenCalled()
})

it("keeps cancellation available if loading workspaces fails", async () => {
  renderPage()
  vi.mocked(apiFetch).mockImplementation(async (path) => {
    if (path.startsWith("/oauth/apps/workspaces"))
      throw new Error("Workspaces are unavailable")
    return {
      name: "Thunderbolt",
      issuer: "https://auth.otari.example",
      scopes: ["inference:run"],
      redirect_uri: "http://localhost:5199/oauth/otari",
    }
  })
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Workspaces are unavailable",
  )
  expect(screen.getByRole("button", { name: "Allow access" })).toBeDisabled()
  expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled()
  expect(assign).not.toHaveBeenCalled()
})

it("prevents repeated approval and cancellation while authorization is pending", async () => {
  renderPage()
  const button = await screen.findByRole("button", { name: "Allow access" })
  const cancel = screen.getByRole("button", { name: "Cancel" })
  let finishAuthorization: (value: unknown) => void = () => {}
  const pending = new Promise<unknown>((resolve) => {
    finishAuthorization = resolve
  })
  vi.mocked(apiFetch).mockReturnValue(pending)
  await userEvent.click(button)
  expect(button).toBeDisabled()
  expect(cancel).toBeDisabled()
  await userEvent.click(button)
  expect(
    vi
      .mocked(apiFetch)
      .mock.calls.filter(([path]) => path === "/oauth/apps/authorize"),
  ).toHaveLength(1)
  finishAuthorization({
    redirect_uri:
      "http://localhost:5199/oauth/otari?code=one&state=state-nonce",
  })
  await waitFor(() => expect(assign).toHaveBeenCalledTimes(1))
})

it("does not redirect or offer approval after cached app validation fails", async () => {
  const { client } = renderPage()
  expect(await screen.findByRole("button", { name: "Cancel" })).toBeEnabled()
  vi.mocked(apiFetch).mockRejectedValue(new Error("App registration removed"))
  await act(async () => {
    await client.invalidateQueries()
  })
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "App registration removed",
  )
  expect(
    screen.queryByRole("button", { name: "Cancel" }),
  ).not.toBeInTheDocument()
  expect(
    screen.queryByRole("button", { name: "Allow access" }),
  ).not.toBeInTheDocument()
  expect(assign).not.toHaveBeenCalled()
})

it("passes slash-containing client ids as query parameters and preserves omitted response_type", async () => {
  const params = new URLSearchParams(request)
  params.set("client_id", "team/thunderbolt")
  params.delete("response_type")
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      ...realLocation,
      ...routeLocation(`/oauth/authorize?${params}`),
      assign,
    },
  })
  renderPage()
  await userEvent.click(
    await screen.findByRole("button", { name: "Allow access" }),
  )
  await waitFor(() => expect(assign).toHaveBeenCalled())
  const metadata = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path.startsWith("/oauth/apps/clients?"))
  expect(
    new URL(String(metadata?.[0]), "https://otari.example").searchParams.get(
      "client_id",
    ),
  ).toBe("team/thunderbolt")
  const approval = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  const body = JSON.parse(String(approval?.[1]?.body))
  expect(body.client_id).toBe("team/thunderbolt")
  expect(body).not.toHaveProperty("response_type")
})

it("searches beyond the first workspace page and retains the chosen workspace", async () => {
  renderPage([{ id: "first", name: "First workspace" }])
  vi.mocked(apiFetch).mockImplementation(async (path) => {
    if (path.startsWith("/oauth/apps/workspaces")) {
      const search = new URL(path, "https://otari.example").searchParams.get(
        "search",
      )
      return search
        ? { data: [{ id: "last", name: "Research" }], count: 1 }
        : { data: [{ id: "first", name: "First workspace" }], count: 100001 }
    }
    if (path === "/oauth/apps/authorize")
      return { redirect_uri: "http://localhost:5199/oauth/otari?code=grant" }
    return {
      name: "Thunderbolt",
      issuer: "https://auth.otari.example",
      scopes: ["inference:run"],
      redirect_uri: "http://localhost:5199/oauth/otari",
    }
  })
  const user = userEvent.setup()
  const input = await screen.findByRole("combobox", { name: "Workspace" })
  await user.type(input, "Research")
  await user.click(await screen.findByRole("option", { name: "Research" }))
  await waitFor(() => expect(input).toHaveValue("Research"))
  const button = screen.getByRole("button", { name: "Allow access" })
  await waitFor(() => expect(button).toBeEnabled())
  await user.click(button)
  await waitFor(() => expect(assign).toHaveBeenCalled())
  const approval = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  expect(JSON.parse(String(approval?.[1]?.body)).workspace_id).toBe("last")
  const searches = vi
    .mocked(apiFetch)
    .mock.calls.filter(([path]) => path.startsWith("/oauth/apps/workspaces"))
  expect(
    searches.some(
      ([path]) =>
        new URL(path, "https://otari.example").searchParams.get("search") ===
        "Research",
    ),
  ).toBe(true)
})

const MCP_CLIENT = {
  name: "Claude Code",
  verified: false,
  spend_limits: false,
  credential: "access_token" as const,
  scopes: [],
}

it("gives a self-registered client a read-only token with no workspace or limit", async () => {
  renderPage(undefined, undefined, MCP_CLIENT)
  expect(
    await screen.findByRole("heading", { name: "Connect Claude Code" }),
  ).toBeVisible()
  expect(
    await screen.findByText(/Otari has not verified this site/),
  ).toBeVisible()
  expect(screen.getByText(/cannot change anything or call/)).toBeVisible()
  expect(screen.queryByText("Workspace")).not.toBeInTheDocument()
  expect(
    screen.queryByLabelText("Spending limit (USD)"),
  ).not.toBeInTheDocument()
  expect(
    screen.queryByText(/Requests count toward your budgets/),
  ).not.toBeInTheDocument()
  expect(
    vi
      .mocked(apiFetch)
      .mock.calls.some(([path]) => path.startsWith("/oauth/apps/workspaces")),
  ).toBe(false)
  expect(await screen.findByText("Acme")).toBeVisible()
  expect(screen.queryByText("Organization")).not.toBeInTheDocument()
  expect(screen.queryByText(/Because you operate/)).not.toBeInTheDocument()

  await userEvent.click(screen.getByRole("button", { name: "Allow access" }))
  await waitFor(() =>
    expect(assign).toHaveBeenCalledWith(expect.stringContaining("?code=grant")),
  )
  const call = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  expect(JSON.parse(String(call?.[1]?.body))).toEqual({
    ...Object.fromEntries(request),
    scopes: [],
    expiration: "30-days",
    organization_id: "org-one",
  })
})

it("names the organization in a self-registered client's subtitle", async () => {
  renderPage(undefined, undefined, MCP_CLIENT)
  expect((await screen.findByText("Acme")).parentElement).toHaveTextContent(
    "Claude Code wants to read Acme, as you.",
  )
  expect(screen.getByText(/Revoke anytime from Account settings/)).toBeVisible()
})

it("ignores an expiry a self-registered client's link suggests", async () => {
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      ...realLocation,
      ...routeLocation(`/oauth/authorize?${request}&expiration=never`),
      assign,
    },
  })
  renderPage(undefined, undefined, MCP_CLIENT)
  await screen.findByText("Acme")
  await userEvent.click(screen.getByRole("button", { name: "Allow access" }))
  await waitFor(() => expect(assign).toHaveBeenCalled())
  const call = vi
    .mocked(apiFetch)
    .mock.calls.find(([path]) => path === "/oauth/apps/authorize")
  expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({
    expiration: "30-days",
  })
  expect(JSON.parse(String(call?.[1]?.body))).not.toHaveProperty("workspace_id")
})

it("says only that there is no organization to connect", async () => {
  renderPage(undefined, undefined, MCP_CLIENT, false)

  expect(
    await screen.findByText("You aren’t in an organization to connect."),
  ).toBeVisible()
  expect(screen.queryByRole("alert")).not.toBeInTheDocument()
})
