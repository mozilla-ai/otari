import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { MailReadiness } from "@/client"
import { AuthProvider } from "@/features/auth/AuthContext"
import { rememberSignInAddress } from "@/features/auth/signInAddress"
import { forgetSignInReason } from "@/features/auth/signInReason"
import { AcceptInvitationPage } from "@/features/invitations/AcceptInvitationPage"
import { readInvitationToken } from "@/features/invitations/invitationHandoff"
import { ApiError, apiFetch } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { ThemeProvider } from "@/shared/hooks/useTheme"
import { bootstrap } from "@/tests/fixtures"

// Mocks apiFetch, not the hooks, so TanStack Query stays real and a loading or
// error state comes from the real hook.
vi.mock("@/shared/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/shared/api/client")>()
  return { ...actual, apiFetch: vi.fn() }
})

// Spied, not read back: the sign-in screen takes these on mount, so nothing is
// left to read afterwards.
vi.mock("@/features/auth/signInAddress", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/features/auth/signInAddress")>()
  return { ...actual, rememberSignInAddress: vi.fn() }
})

// The marker AuthProvider seeds `isAuthenticated` from. Set rather than mocked
// the hook, so the signed-in case runs the same context the app runs.
const SESSION_MARKER = "otari.dashboard.hasSession"

function mockApi(
  opts: {
    previewError?: string
    acceptError?: string
    declineError?: string
    /** Whose session this browser holds; omitted, the profile read 404s. */
    sessionEmail?: string
    /** A status the profile read fails with instead. */
    profileStatus?: number
    organizationName?: string
    inviterName?: string | null
    inviterEmail?: string | null
    workspaceNames?: string[]
    provenDomains?: string[]
  } = {},
) {
  const answered: { path: string; body: unknown }[] = []
  vi.mocked(apiFetch).mockImplementation(async (path, init) => {
    const url = String(path)
    if (url === "/invitations/validate") {
      if (opts.previewError) {
        throw new ApiError(404, opts.previewError)
      }
      return {
        invited_email: "ada@example.com",
        inviter_email: opts.inviterEmail ?? null,
        inviter_name: opts.inviterName ?? null,
        organization_name: opts.organizationName ?? "Acme",
        proven_domains: opts.provenDomains ?? [],
        role: "admin",
        workspace_names: opts.workspaceNames ?? [],
      } as never
    }
    if (url === "/auth/profile") {
      if (opts.profileStatus !== undefined) {
        throw new ApiError(opts.profileStatus, "Internal server error")
      }
      if (opts.sessionEmail === undefined) {
        throw new ApiError(404, "Not Found")
      }
      return {
        user_id: "33333333-3333-3333-3333-333333333333",
        email: opts.sessionEmail,
        full_name: null,
        has_password: true,
        claims_deployment: false,
      } as never
    }
    if (url === "/invitations/accept") {
      if (opts.acceptError) {
        throw new ApiError(403, opts.acceptError)
      }
      answered.push({ path: url, body: JSON.parse(String(init?.body)) })
      return {
        organization_id: "99999999-9999-9999-9999-999999999999",
        organization_name: opts.organizationName ?? "Acme",
        role: "admin",
      } as never
    }
    if (url === "/invitations/decline") {
      if (opts.declineError) {
        throw new ApiError(404, opts.declineError)
      }
      answered.push({ path: url, body: JSON.parse(String(init?.body)) })
      return undefined as never
    }
    throw new Error(`Unexpected apiFetch call: ${url}`)
  })
  return answered
}

// Mail-ready by default: that is the deployment that sent this link.
function renderPage(
  route: string,
  { mail = "delivers" as MailReadiness } = {},
) {
  window.history.replaceState(null, "", route)
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <ThemeProvider>
      <QueryClientProvider client={client}>
        <AuthProvider>
          <DeploymentProvider value={bootstrap({ mail })}>
            <AcceptInvitationPage />
          </DeploymentProvider>
        </AuthProvider>
      </QueryClientProvider>
    </ThemeProvider>,
  )
}

afterEach(() => {
  vi.restoreAllMocks()
  forgetSignInReason()
  window.history.replaceState(null, "", "/")
  window.localStorage.clear()
  window.sessionStorage.clear()
})

describe("AcceptInvitationPage", () => {
  it("shows what the invitation offers to anyone holding the link", async () => {
    mockApi({
      organizationName: "Northwind",
      inviterName: "Li Wei",
      workspaceNames: ["Production", "Staging"],
      provenDomains: ["northwind.test"],
    })
    renderPage("/accept-invitation#token=abc123")

    expect(await screen.findByText(/has invited/)).toHaveTextContent(
      "Northwind has invited ada@example.com to join with the admin role.",
    )
    expect(screen.getByText("Invited by Li Wei.")).toBeInTheDocument()
    expect(
      screen.getByText("Joining Production and Staging."),
    ).toBeInTheDocument()
    expect(
      screen.getByText("This organization has proven northwind.test."),
    ).toBeInTheDocument()
  })

  it("falls back to the inviter's address where their account has no name", async () => {
    mockApi({ inviterEmail: "li.wei@northwind.test" })
    renderPage("/accept-invitation#token=abc123")

    expect(
      await screen.findByText("Invited by li.wei@northwind.test."),
    ).toBeInTheDocument()
  })

  it("accepts for a session that holds the invited address", async () => {
    window.localStorage.setItem(SESSION_MARKER, "1")
    const answered = mockApi({ sessionEmail: "ada@example.com" })
    const user = userEvent.setup()
    renderPage("/accept-invitation#token=abc123")

    await user.click(
      await screen.findByRole("button", { name: "Accept invitation" }),
    )

    expect(answered).toEqual([
      { path: "/invitations/accept", body: { token: "abc123" } },
    ])
    expect(await screen.findByText(/now a member of/)).toHaveTextContent(
      "You are now a member of Acme, with the admin role.",
    )
  })

  it("sends a signed-out visitor to sign in without leaving this link", async () => {
    mockApi({ organizationName: "Northwind" })
    const user = userEvent.setup()
    renderPage("/accept-invitation#token=abc123")

    await user.click(
      await screen.findByRole("button", { name: "Sign in to accept" }),
    )

    expect(window.location.pathname).toBe("/accept-invitation")
    expect(window.location.hash).toBe("#token=abc123")
    expect(
      await screen.findByText("Sign in to join Northwind."),
    ).toBeInTheDocument()
    expect(rememberSignInAddress).toHaveBeenCalledWith("ada@example.com")
    // A provider round trip returns to this page without its fragment, so the
    // token has to be kept before the visitor leaves.
    expect(readInvitationToken()).toBe("abc123")
  })

  it("keeps the token in this browser for the sign-up trip, not in the link", async () => {
    mockApi()
    const user = userEvent.setup()
    renderPage("/accept-invitation#token=abc123")

    const signup = await screen.findByRole("link", {
      name: "Create an account instead",
    })
    expect(signup).toHaveAttribute(
      "href",
      "/signup?email=ada%40example.com&returnTo=%2Faccept-invitation",
    )

    await user.click(signup)

    expect(readInvitationToken()).toBe("abc123")
  })

  it("reads the kept token when the trip back carries no fragment", async () => {
    window.sessionStorage.setItem("otari.dashboard.invitationToken", "abc123")
    window.localStorage.setItem(SESSION_MARKER, "1")
    const answered = mockApi({ sessionEmail: "ada@example.com" })
    const user = userEvent.setup()
    renderPage("/accept-invitation")

    await user.click(
      await screen.findByRole("button", { name: "Accept invitation" }),
    )

    expect(answered).toEqual([
      { path: "/invitations/accept", body: { token: "abc123" } },
    ])
  })

  it("forgets the kept token once the invitation is accepted", async () => {
    window.sessionStorage.setItem("otari.dashboard.invitationToken", "abc123")
    window.localStorage.setItem(SESSION_MARKER, "1")
    mockApi({ sessionEmail: "ada@example.com" })
    const user = userEvent.setup()
    renderPage("/accept-invitation")

    await user.click(
      await screen.findByRole("button", { name: "Accept invitation" }),
    )
    await screen.findByText(/now a member of/)

    expect(readInvitationToken()).toBe("")
  })

  it("declines a link without a session, and says it stopped working", async () => {
    const answered = mockApi()
    const user = userEvent.setup()
    renderPage("/accept-invitation#token=abc123")

    await user.click(
      await screen.findByRole("button", { name: "Decline invitation" }),
    )

    expect(answered).toEqual([
      { path: "/invitations/decline", body: { token: "abc123" } },
    ])
    expect(await screen.findByText(/no longer works/)).toBeInTheDocument()
  })

  it("tells a session for another address who the invitation is for", async () => {
    window.localStorage.setItem(SESSION_MARKER, "1")
    mockApi({ sessionEmail: "bob@example.com" })
    renderPage("/accept-invitation#token=abc123")

    expect(
      await screen.findByText(/This invitation is for ada@example.com/),
    ).toHaveTextContent("you're signed in as bob@example.com")
    expect(
      screen.getByRole("button", { name: "Sign out and continue" }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Accept invitation" }),
    ).toBeNull()
  })

  it("treats a session whose address cannot be read as someone else's", async () => {
    window.localStorage.setItem(SESSION_MARKER, "1")
    // A 404 is a gateway older than the profile read. The accept would not land
    // on that account either, so it is not the invited one.
    mockApi({})
    renderPage("/accept-invitation#token=abc123")

    expect(
      await screen.findByText(/signed in as someone else/),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Accept invitation" }),
    ).toBeNull()
  })

  it("holds every action when whose session this is cannot be read", async () => {
    window.localStorage.setItem(SESSION_MARKER, "1")
    mockApi({ profileStatus: 500 })
    renderPage("/accept-invitation#token=abc123")

    expect(await screen.findByText(/Internal server error/)).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Accept invitation" }),
    ).toBeNull()
    expect(
      screen.queryByRole("button", { name: "Sign out and continue" }),
    ).toBeNull()
  })

  it("says there is nothing to answer when the link has no token", () => {
    mockApi()
    renderPage("/accept-invitation")

    expect(screen.getByRole("alert")).toHaveTextContent(
      "This link is missing its invitation token",
    )
    expect(apiFetch).not.toHaveBeenCalled()
  })

  it("shows the server's reason when the link opens nothing", async () => {
    mockApi({ previewError: "This invitation is no longer valid." })
    renderPage("/accept-invitation#token=abc123")

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "This invitation is no longer valid.",
    )
    expect(
      screen.getByRole("link", { name: "Back to sign in" }),
    ).toBeInTheDocument()
  })

  it("shows the server's reason when accepting is refused", async () => {
    window.localStorage.setItem(SESSION_MARKER, "1")
    mockApi({
      sessionEmail: "ada@example.com",
      acceptError: "Sign in through your organization to join it.",
    })
    const user = userEvent.setup()
    renderPage("/accept-invitation#token=abc123")

    await user.click(
      await screen.findByRole("button", { name: "Accept invitation" }),
    )

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Sign in through your organization to join it.",
    )
  })
})
