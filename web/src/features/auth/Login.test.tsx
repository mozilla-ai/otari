import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { MailReadiness } from "@/client"
import { useAuth } from "@/features/auth/AuthContext"
import { Login } from "@/features/auth/Login"
import { rememberSignInAddress } from "@/features/auth/signInAddress"
import {
  readSignInReason,
  rememberSignInReason,
} from "@/features/auth/signInReason"
import { readReturnTo, rememberReturnTo } from "@/features/auth/signupReturn"
import { API_ROOT } from "@/shared/api/client"
import { currentRoute } from "@/shared/helpers/appLocation"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { bootstrap } from "@/tests/fixtures"
import { routeLocation } from "@/tests/location"
import { pageShow } from "@/tests/pageShow"
import { AppProviders } from "@/tests/providers"
import { recordEvent, resetTelemetrySpy } from "@/tests/telemetry"

// The telemetry seam, replaced the way a superset build's alias replaces it.
// The base module records nothing, so the funnel this screen fires is only
// observable through a stand-in.
vi.mock("@/shared/telemetry/overlayTelemetry", async () => {
  const { telemetrySpy } = await import("@/tests/telemetry")
  return { useTelemetry: vi.fn(() => telemetrySpy) }
})

// The sign-in screen picks its form from the bootstrap, so every render here
// goes through a DeploymentProvider. Unclaimed (master key) is the default
// because that is what a fresh deployment serves; the password tests override
// `sign_in_methods` the way the gateway does once an operator has claimed it.
function Mounted({
  children,
  signInMethods = ["master_key"],
  mail = "none",
  maintenanceMode = false,
  oauthProviders = [],
  openSignup = false,
  organizationOidcEnabled = true,
  termsUrl = null,
}: {
  children: React.ReactNode
  signInMethods?: ("master_key" | "password" | "passkey")[]
  mail?: MailReadiness
  maintenanceMode?: boolean
  oauthProviders?: string[]
  openSignup?: boolean
  organizationOidcEnabled?: boolean
  termsUrl?: string | null
}) {
  return (
    <AppProviders>
      <DeploymentProvider
        value={bootstrap({
          sign_in_methods: signInMethods,
          mail,
          maintenance_mode: maintenanceMode,
          oauth_providers: oauthProviders,
          open_signup: openSignup,
          organization_oidc_enabled: organizationOidcEnabled,
          terms_url: termsUrl,
        })}
      >
        {children}
      </DeploymentProvider>
    </AppProviders>
  )
}

function Harness() {
  const { isAuthenticated } = useAuth()
  return isAuthenticated ? <div>SIGNED IN</div> : <Login />
}

function SignOutThenLoginHarness() {
  const { isAuthenticated, logout } = useAuth()
  return isAuthenticated ? (
    <button type="button" onClick={logout}>
      Sign out
    </button>
  ) : (
    <Login />
  )
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

vi.mock("@/features/auth/overlayPublicAuthFields", () => ({
  PublicAuthFields: ({ page, isBusy }: { page: string; isBusy: boolean }) => (
    <p>{`fields for ${page}, ${isBusy ? "busy" : "idle"}`}</p>
  ),
}))

vi.mock("@/features/auth/overlayLoginRefusalHint", () => ({
  LOGIN_REFUSAL_HINT_ID: "refusal-hint",
  LoginRefusalHint: ({
    email,
    refused,
  }: {
    email: string
    refused: boolean
  }) => (
    <div data-testid="refusal-seam">
      {refused ? <p id="refusal-hint">{`refusal hint for ${email}`}</p> : null}
    </div>
  ),
}))

// The sign-in reason seam, passed through to the base resolver unless a test
// stands in for an edition that resolves a reason of its own.
const editionReason = vi.hoisted(() => ({ current: null as string | null }))
vi.mock("@/features/auth/overlaySignInReason", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/features/auth/overlaySignInReason")>()
  return {
    useSignInReason: () => {
      const base = actual.useSignInReason()
      return editionReason.current ?? base
    },
  }
})

describe("Login, sent here for a reason", () => {
  afterEach(() => {
    editionReason.current = null
  })

  it.each([
    [["password"], "One account for every model."],
    [["master_key"], "Sign in with your master key to browse models"],
  ] as const)(
    "says the reason in place of the default description (%s)",
    (signInMethods, defaultText) => {
      rememberSignInReason("Sign in to join Acme.")
      render(
        <Mounted signInMethods={[...signInMethods]}>
          <Login />
        </Mounted>,
      )

      expect(screen.getByText("Sign in to join Acme.")).toBeInTheDocument()
      expect(screen.queryByText(new RegExp(defaultText))).toBeNull()
      // Not the extra status line a notice draws.
      expect(screen.queryByRole("status")).toBeNull()
      expect(readSignInReason()).toBeNull()
    },
  )

  it("keeps the default description when nothing gave a reason", () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Login />
      </Mounted>,
    )

    expect(screen.getByText("One account for every model.")).toBeInTheDocument()
  })

  it("says the reason an edition's resolver gives", () => {
    editionReason.current = "Sign in to finish your subscription."
    render(
      <Mounted signInMethods={["password"]}>
        <Login />
      </Mounted>,
    )

    expect(
      screen.getByText("Sign in to finish your subscription."),
    ).toBeInTheDocument()
    expect(screen.queryByText("One account for every model.")).toBeNull()
  })
})

describe("Login", () => {
  it("leaves the edition's region choice to the page's header, not the card", () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Login />
      </Mounted>,
    )

    expect(screen.queryByText(/fields for login/)).toBeNull()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("signs in by exchanging the master key for a session, never storing the key", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ expires_at: "2026-07-30T00:00:00Z" }))
    const user = userEvent.setup()

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Master key"), "sk-correct")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()

    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe(`${API_ROOT}/auth/session`)
    expect(init?.method).toBe("POST")
    expect(init?.body).toBe(JSON.stringify({ master_key: "sk-correct" }))
    // The raw key must not land in any JS-readable storage.
    expect(window.localStorage.getItem("otari.dashboard.hasSession")).toBe("1")
    expect(Object.values({ ...window.localStorage })).not.toContain(
      "sk-correct",
    )
    expect(Object.values({ ...window.sessionStorage })).not.toContain(
      "sk-correct",
    )
  })

  it("offers no signup or recovery link on a gateway that cannot send mail", async () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    // Hidden rather than offered and then refused with a 503: all three flows
    // begin by sending a message.
    expect(screen.queryByRole("link", { name: /Set your password/ })).toBeNull()
    expect(
      screen.queryByRole("link", { name: /Forgot your password/ }),
    ).toBeNull()
    // Opened last: the verification link lives in the Help popover, which
    // renders nothing while closed, so asserting its absence from the closed
    // page would pass whatever the bootstrap said.
    await userEvent.setup().click(screen.getByRole("button", { name: "Help" }))
    expect(screen.queryByRole("link", { name: /verification link/ })).toBeNull()
  })

  it("links to signup, recovery and a fresh verification link once mail works", async () => {
    render(
      <Mounted signInMethods={["password"]} mail="delivers">
        <Harness />
      </Mounted>,
    )

    expect(
      screen.getByRole("link", { name: /Set your password/ }),
    ).toHaveAttribute("href", "/signup")
    expect(
      screen.getByRole("link", { name: /Forgot your password/ }),
    ).toHaveAttribute("href", "/recover-password")
    await userEvent.setup().click(screen.getByRole("button", { name: "Help" }))
    expect(
      screen.getByRole("link", { name: /verification link/ }),
    ).toHaveAttribute("href", "/resend-verification")
  })

  it("hides recovery on an unclaimed deployment, where no password exists to reset", async () => {
    render(
      <Mounted mail="delivers">
        <Harness />
      </Mounted>,
    )

    // Signup still stands: a member an organization invited claims it here.
    // Asserted before Help opens, because the open popover is a dialog and
    // takes the rest of the page out of the accessibility tree behind it.
    expect(
      screen.getByRole("link", { name: /Set your password/ }),
    ).toBeInTheDocument()
    // Both recovery links sit in the Help popover on this branch, so it has to
    // be open for their absence to mean anything.
    await userEvent.setup().click(screen.getByRole("button", { name: "Help" }))
    expect(
      screen.queryByRole("link", { name: /Forgot your password/ }),
    ).toBeNull()
    expect(screen.queryByRole("link", { name: /verification link/ })).toBeNull()
  })

  it("shows the password form when both typed credentials are published", () => {
    render(
      <Mounted signInMethods={["master_key", "password"]}>
        <Harness />
      </Mounted>,
    )

    expect(screen.getByLabelText("Email")).toBeInTheDocument()
    expect(screen.getByLabelText("Password")).toBeInTheDocument()
    expect(screen.queryByLabelText("Master key")).toBeNull()
  })

  it("swaps to the master-key box on request, and back", async () => {
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["master_key", "password"]}>
        <Harness />
      </Mounted>,
    )

    await user.click(
      screen.getByRole("button", { name: "Use your master key" }),
    )

    expect(screen.getByLabelText("Master key")).toBeInTheDocument()
    expect(screen.queryByLabelText("Email")).toBeNull()

    await user.click(
      screen.getByRole("button", { name: "Use your email and password" }),
    )

    expect(screen.getByLabelText("Email")).toBeInTheDocument()
  })

  it("signs in with a member password on a deployment nobody has claimed", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(
        new Response(JSON.stringify({ user_id: "u1" }), { status: 200 }),
      )
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["master_key", "password"]}>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Email"), "member@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()
    const body = String(
      (fetchSpy.mock.calls[0]?.[1] as RequestInit | undefined)?.body,
    )
    expect(JSON.parse(body)).toEqual({
      email: "member@example.com",
      password: "correct-horse",
    })
  })

  it("offers no swap when the gateway publishes one typed credential", () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    expect(
      screen.queryByRole("button", { name: /Use your master key/ }),
    ).toBeNull()
  })

  it("offers recovery to a member holding a password on an unclaimed deployment", () => {
    render(
      <Mounted mail="delivers" signInMethods={["master_key", "password"]}>
        <Harness />
      </Mounted>,
    )

    expect(
      screen.getByRole("link", { name: /Forgot your password/ }),
    ).toBeInTheDocument()
  })

  it("invites registration rather than a claim where signup is open", () => {
    render(
      <Mounted mail="delivers" openSignup>
        <Harness />
      </Mounted>,
    )

    expect(
      screen.getByRole("link", { name: /Create an account/ }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: /Set your password/ })).toBeNull()
  })

  it("takes the mail-only ways in away where a link reaches no mailbox", () => {
    // Signup, recovery and a verification resend each depend on a link arriving,
    // and the endpoints behind them refuse on such a deployment, so a link here
    // would offer a flow the server does not serve.
    render(
      <Mounted
        mail="none"
        openSignup
        signInMethods={["master_key", "password"]}
      >
        <Harness />
      </Mounted>,
    )

    expect(screen.queryByRole("link", { name: /Create an account/ })).toBeNull()
    expect(
      screen.queryByRole("link", { name: /Forgot your password/ }),
    ).toBeNull()
  })

  it("links to the auth-free welcome page", async () => {
    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    await userEvent.setup().click(screen.getByRole("button", { name: "Help" }))
    const link = screen.getByRole("link", { name: /welcome/i })
    expect(link).toHaveAttribute("href", "/welcome")
  })

  // The note under the rule explains what becomes of the credential, so it has
  // to name the credential the form above actually took. One block served both
  // branches before, telling anyone signing in with an email and password that
  // their "master key" was exchanged for a cookie.
  it("names the master key in the credential note on an unclaimed deployment", async () => {
    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    await userEvent.setup().click(screen.getByRole("button", { name: "Help" }))
    expect(
      screen.getByText(/master key/, { selector: "a" }),
    ).toBeInTheDocument()
    expect(screen.queryByText(/^Your password is sent once/)).toBeNull()
  })

  it("names the password in the credential note once the deployment is claimed", async () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    await userEvent.setup().click(screen.getByRole("button", { name: "Help" }))
    expect(
      screen.getByText(/Your password is sent once and exchanged/),
    ).toBeInTheDocument()
    // And the master-key link is gone with it: `/welcome` documents the
    // bootstrap credential, which is not the one this form takes any more.
    expect(screen.queryByText(/master key/, { selector: "a" })).toBeNull()
  })

  it("shows an error and stays on the form when the key is rejected", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Invalid master key" }, 401),
    )
    const user = userEvent.setup()

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Master key"), "sk-wrong")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    // The gateway's own detail, verbatim, rather than a string this screen
    // guessed: it is the only party that knows which refusal happened.
    expect(await screen.findByText("Invalid master key")).toBeInTheDocument()
    expect(screen.queryByText("SIGNED IN")).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Sign in" })).toBeInTheDocument()
  })

  it("asks for email and password once the deployment has been claimed", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse({ expires_at: "2026-07-30T00:00:00Z" }))
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    expect(screen.queryByLabelText("Master key")).not.toBeInTheDocument()

    await user.type(screen.getByLabelText("Email"), "operator@example.com")
    await user.type(screen.getByLabelText("Password"), "a-real-password")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()

    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe(`${API_ROOT}/auth/session`)
    expect(init?.body).toBe(
      JSON.stringify({
        email: "operator@example.com",
        password: "a-real-password",
      }),
    )
    // Neither half of the credential may land in JS-readable storage.
    const stored = [
      ...Object.values({ ...window.localStorage }),
      ...Object.values({ ...window.sessionStorage }),
    ]
    expect(stored).not.toContain("a-real-password")
    expect(stored).not.toContain("operator@example.com")
  })

  it("names the empty box on submit rather than posting a half credential", async () => {
    // The button used to be disabled until both halves were typed, which made
    // white on the brand tint at 1.95:1 the resting state of the whole screen.
    // It is enabled from the start now, so the guard has to hold here: an empty
    // box is refused locally, and the operator is told which one to fill.
    const fetchMock = vi.spyOn(globalThis, "fetch")
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    const submitButton = screen.getByRole("button", { name: "Sign in" })
    expect(submitButton).toBeEnabled()

    await user.click(submitButton)
    expect(await screen.findByText("Enter your email.")).toBeInTheDocument()
    expect(screen.getByLabelText("Email")).toHaveAttribute(
      "aria-describedby",
      "login-email-error",
    )
    expect(screen.getByRole("alert")).toHaveAttribute("id", "login-email-error")
    expect(fetchMock).not.toHaveBeenCalled()

    await user.type(screen.getByLabelText("Email"), "operator@example.com")
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    expect(await screen.findByText("Enter your password.")).toBeInTheDocument()
    expect(screen.getByLabelText("Password")).toHaveAttribute(
      "aria-describedby",
      "login-password-error",
    )
    expect(fetchMock).not.toHaveBeenCalled()

    // Only once both halves are there does anything reach the gateway.
    fetchMock.mockResolvedValue(
      jsonResponse({ expires_at: "2026-07-30T00:00:00Z" }),
    )
    await user.type(screen.getByLabelText("Password"), "a-real-password")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()
    expect(fetchMock.mock.calls[0]?.[0]).toBe(`${API_ROOT}/auth/session`)
  })

  it("reports a malformed email locally instead of using browser validation", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch")
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Email"), "not-an-email")
    await user.type(screen.getByLabelText("Password"), "a-real-password")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(
      await screen.findByText("Enter a valid email address."),
    ).toBeInTheDocument()
    expect(screen.getByLabelText("Email")).toHaveAttribute(
      "aria-describedby",
      "login-email-error",
    )
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("refuses an empty master key without posting it", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch")
    const user = userEvent.setup()

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    // Whitespace is not a credential either: the read trims before it decides.
    await user.type(screen.getByLabelText("Master key"), "   ")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(
      await screen.findByText("Enter your master key."),
    ).toBeInTheDocument()
    expect(screen.getByLabelText("Master key")).toHaveAttribute(
      "aria-describedby",
      "login-master-key-error",
    )
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("reveals the master key on request so a pasted one can be checked", async () => {
    const user = userEvent.setup()

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    expect(screen.getByLabelText("Master key")).toHaveAttribute(
      "type",
      "password",
    )

    await user.click(screen.getByRole("button", { name: "Show master key" }))
    expect(screen.getByLabelText("Master key")).toHaveAttribute("type", "text")

    await user.click(screen.getByRole("button", { name: "Hide master key" }))
    expect(screen.getByLabelText("Master key")).toHaveAttribute(
      "type",
      "password",
    )
  })

  it("keeps the credential inputs unfocused on mount", () => {
    // autoFocus here raised the soft keyboard over half a phone screen on every
    // page load, and made a focus ring the screen's resting state.
    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    expect(screen.getByLabelText("Master key")).not.toHaveFocus()
  })

  it("shows the gateway's own wording when a password is rejected", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Incorrect email or password" }, 401),
    )
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Email"), "operator@example.com")
    await user.type(screen.getByLabelText("Password"), "wrong")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(
      await screen.findByText("Incorrect email or password"),
    ).toBeInTheDocument()
    expect(screen.queryByText("SIGNED IN")).not.toBeInTheDocument()
  })

  it("hands the edition's refusal hint the typed address after a rejected password, until either box changes", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Incorrect email or password" }, 401),
    )
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    // Mounted before any refusal, so a live region in it is there to announce.
    expect(screen.getByTestId("refusal-seam")).toBeInTheDocument()
    expect(screen.queryByText(/refusal hint/)).toBeNull()
    expect(screen.getByLabelText("Password")).not.toHaveAttribute(
      "aria-describedby",
    )
    await user.type(screen.getByLabelText("Email"), " operator@example.com ")
    await user.type(screen.getByLabelText("Password"), "wrong")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(
      await screen.findByText("refusal hint for operator@example.com"),
    ).toBeInTheDocument()
    expect(screen.getByLabelText("Password")).toHaveAttribute(
      "aria-describedby",
      "login-password-error refusal-hint",
    )

    await user.type(screen.getByLabelText("Password"), "x")
    expect(screen.queryByText(/refusal hint/)).toBeNull()
    expect(screen.getByLabelText("Password")).not.toHaveAttribute(
      "aria-describedby",
    )
  })

  it("drops the refusal hint when the address is edited", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Incorrect email or password" }, 401),
    )
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Email"), "operator@example.com")
    await user.type(screen.getByLabelText("Password"), "wrong")
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    expect(await screen.findByText(/refusal hint for/)).toBeInTheDocument()

    await user.type(screen.getByLabelText("Email"), "x")
    expect(screen.queryByText(/refusal hint/)).toBeNull()
  })

  it("offers no refusal hint for a refusal that is not a rejected password", async () => {
    const user = userEvent.setup()
    const fetchMock = vi.spyOn(globalThis, "fetch")

    // An unverified address has its own remedy, the resend link.
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ detail: "Verify your email before signing in" }, 403),
    )
    const first = render(
      <Mounted signInMethods={["password"]} mail="delivers">
        <Harness />
      </Mounted>,
    )
    await user.type(screen.getByLabelText("Email"), "member@example.com")
    await user.type(screen.getByLabelText("Password"), "right-but-unverified")
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    expect(
      await screen.findByText("Verify your email before signing in"),
    ).toBeInTheDocument()
    expect(screen.queryByText(/refusal hint/)).toBeNull()
    expect(screen.getByLabelText("Password")).toHaveAttribute(
      "aria-describedby",
      "login-password-error",
    )
    first.unmount()

    // The gateway being unreachable says nothing about the account.
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"))
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )
    await user.type(screen.getByLabelText("Email"), "member@example.com")
    await user.type(screen.getByLabelText("Password"), "whatever")
    await user.click(screen.getByRole("button", { name: "Sign in" }))
    await screen.findByRole("alert")
    expect(screen.queryByText(/refusal hint/)).toBeNull()
  })

  it("offers no refusal hint on the master-key form", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Invalid master key" }, 401),
    )
    const user = userEvent.setup()

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Master key"), "wrong-key")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText("Invalid master key")).toBeInTheDocument()
    expect(screen.queryByText(/refusal hint/)).toBeNull()
  })

  it("offers a fresh verification link when sign-in is refused for an unverified address", async () => {
    // The password path's only 403 is the unverified-address refusal, whose
    // wording tells the reader to request a new verification email. Without
    // the link the sentence is a dead end.
    const refusal =
      "Verify your email before signing in; request a new verification email if yours expired"
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: refusal }, 403),
    )
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]} mail="delivers">
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Email"), "member@example.com")
    await user.type(screen.getByLabelText("Password"), "right-but-unverified")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText(refusal)).toBeInTheDocument()
    expect(
      screen.getByRole("link", { name: "Send a new verification link" }),
    ).toHaveAttribute("href", "/resend-verification")

    // The link describes the refusal, not the page, so typing takes both away.
    await user.type(screen.getByLabelText("Password"), "x")
    expect(screen.queryByText(refusal)).toBeNull()
    expect(
      screen.queryByRole("link", { name: "Send a new verification link" }),
    ).toBeNull()
  })

  it("renders the unverified refusal without a link on a gateway that cannot mail one", async () => {
    // The resend page starts by sending a message, so on a mailless gateway
    // the link would lead to a flow that can only 503. The refusal still
    // renders; hiding the action is the same call the mail state already makes
    // for signup and recovery.
    const refusal =
      "Verify your email before signing in; request a new verification email if yours expired"
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: refusal }, 403),
    )
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Email"), "member@example.com")
    await user.type(screen.getByLabelText("Password"), "right-but-unverified")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText(refusal)).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: /verification link/ })).toBeNull()
  })

  it("surfaces the retirement message when a stale client posts a master key to a claimed deployment", async () => {
    // A 403 is not a wrong credential, and rendering "Invalid master key." over
    // it (what this screen did before it could post a password) tells the
    // operator to retry the one thing that cannot work.
    const retired =
      "Master-key sign-in is retired on this deployment: it has been claimed with a password."
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: retired }, 403),
    )
    const user = userEvent.setup()

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Master key"), "sk-correct-but-late")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText(retired)).toBeInTheDocument()
    expect(screen.queryByText("Invalid master key.")).not.toBeInTheDocument()
    // A master-key 403 is retirement, not an unverified address.
    expect(screen.queryByRole("link", { name: /verification link/ })).toBeNull()
  })

  it("offers no credential box when the gateway reports it cannot mint a session", async () => {
    // /api/v1/bootstrap answers [] when it cannot reach its database. A form here
    // could only ever be refused, and on a claimed deployment the fallback form
    // would be the master-key one, whose refusal reads as "wrong key".
    render(
      <Mounted signInMethods={[]}>
        <Harness />
      </Mounted>,
    )

    expect(screen.getByText("Otari sign-in is unavailable")).toBeInTheDocument()
    expect(screen.queryByLabelText("Master key")).not.toBeInTheDocument()
    expect(screen.queryByLabelText("Email")).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Sign in" }),
    ).not.toBeInTheDocument()
  })

  it("says the gateway is under maintenance instead of offering a doomed form", async () => {
    // The freeze refuses both credentials, so a form here could only ever be
    // refused, and a master-key refusal reads as "wrong key" to anyone who does
    // not already know a redeploy is under way.
    render(
      <Mounted maintenanceMode>
        <Harness />
      </Mounted>,
    )

    expect(screen.getByText("Otari is under maintenance")).toBeInTheDocument()
    expect(screen.queryByLabelText("Master key")).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Sign in" }),
    ).not.toBeInTheDocument()
  })

  it("renders the gateway's own 503 wording for a tab that was open before the freeze", async () => {
    // This tab loaded its bootstrap while sign-ins were still open, so it has
    // the form. The refusal has to arrive as a refusal and not as a fault.
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(
        {
          detail:
            "This gateway is in maintenance mode and is not starting new dashboard sessions right now.",
        },
        503,
      ),
    )
    const user = userEvent.setup()

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Master key"), "sk-correct")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText(/maintenance mode/)).toBeInTheDocument()
    expect(screen.queryByText("SIGNED IN")).not.toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalled()
  })

  it("refuses a new credential while a prior sign-out's revocation is still in flight", async () => {
    window.localStorage.setItem("otari.dashboard.hasSession", "1")

    let resolveDelete!: () => void
    const deletePending = new Promise<Response>((resolve) => {
      resolveDelete = () => resolve(new Response(null, { status: 204 }))
    })
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation((_input, init) => {
        if (init?.method === "DELETE") {
          return deletePending
        }
        return Promise.resolve(
          jsonResponse({ expires_at: "2026-07-30T00:00:00Z" }),
        )
      })
    const user = userEvent.setup()

    render(
      <Mounted>
        <SignOutThenLoginHarness />
      </Mounted>,
    )

    await user.click(screen.getByRole("button", { name: "Sign out" }))

    // Local sign-out lands immediately, before the DELETE resolves.
    const keyField = await screen.findByLabelText("Master key")
    await user.type(keyField, "sk-new")

    const submitButton = screen.getByRole("button", {
      name: "Finishing sign-out…",
    })
    expect(submitButton).toBeDisabled()

    // The submit event straight at the form, rather than a press on the
    // disabled button, and the difference is not cosmetic.
    //
    // A press is not a path a browser has here: Chromium delivers pointerdown
    // and pointerup to a disabled control but no mousedown, mouseup or click,
    // so there is no activation for the guard to refuse. Under jsdom the
    // synthesized press did not vanish either: it produced a submit event 81ms
    // later, once the revocation had settled and the button read "Sign in",
    // which signed in with no further interaction and left this test racing
    // its own next click. That race is what made this test fail about one full
    // run in three. Enter is no substitute: implicit submission goes through
    // the default button, which is disabled, so it reaches nothing and the
    // assertion below would hold with the guard deleted.
    //
    // So the guard is exercised where it actually lives, on the submit handler,
    // by dispatching the event the handler is bound to. Removing
    // `isSigningOut` from `submit`'s guard fails this line.
    fireEvent.submit(keyField.closest("form") as HTMLFormElement)

    // Blocked: no sign-in POST was attempted while the old sign-out was pending.
    expect(
      fetchMock.mock.calls.some(([, init]) => init?.method === "POST"),
    ).toBe(false)

    resolveDelete()
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Sign in" })).toBeEnabled()
    })

    await user.click(screen.getByRole("button", { name: "Sign in" }))

    // Back to authenticated: SignOutThenLoginHarness renders the "Sign out"
    // button again once isAuthenticated flips true.
    expect(
      await screen.findByRole("button", { name: "Sign out" }),
    ).toBeInTheDocument()
    const postCall = fetchMock.mock.calls.find(
      ([, init]) => init?.method === "POST",
    )
    expect(postCall?.[1]?.body).toBe(JSON.stringify({ master_key: "sk-new" }))
  })
})

describe("the telemetry the sign-in screen records", () => {
  beforeEach(() => {
    resetTelemetrySpy()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("records a master-key sign-in under the credential it used", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ expires_at: "2026-07-30T00:00:00Z" }),
    )

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Master key"), "otari-mk-secret")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    await waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_SUCCESS, {
        authentication_method: "master_key",
      })
    })
  })

  it("separates a password sign-in from a master-key one", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ expires_at: "2026-07-30T00:00:00Z" }),
    )

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Email"), "ops@example.com")
    await userEvent.type(screen.getByLabelText("Password"), "hunter22")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    await waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_SUCCESS, {
        authentication_method: "password",
      })
    })
  })

  it("records a refused credential without recording the credential", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Invalid master key." }, 401),
    )

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Master key"), "wrong-key")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    await waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: "master_key",
        error_code: "http_401",
      })
    })
    // Nothing typed into the form reaches an event: not the key, and not the
    // gateway's own sentence about it.
    for (const [, properties] of recordEvent.mock.calls) {
      expect(JSON.stringify(properties ?? {})).not.toContain("wrong-key")
    }
  })

  it("records a failed request under its status rather than its message", async () => {
    // 500 rather than 503: a 503 the gateway wrote is maintenance mode and
    // comes back as a refusal, not a throw (see `createSession`). This is the
    // fault path.
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Gateway is unwell." }, 500),
    )

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Master key"), "otari-mk-secret")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    await waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: "master_key",
        error_code: "http_500",
        status: 500,
      })
    })
  })

  it("records a refusal the form made itself, before any request", async () => {
    // This screen deliberately leaves its button enabled on an empty box and
    // validates on submit, which is the moment there is something to record.
    const fetchMock = vi.spyOn(globalThis, "fetch")

    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    expect(recordEvent).toHaveBeenCalledWith(
      TELEMETRY_EVENTS.FORM_VALIDATION_FAILED,
      { form_name: "login", errors: ["email_required"] },
    )
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("names a malformed address as a different refusal from a missing one", async () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Email"), "not-an-address")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    expect(recordEvent).toHaveBeenCalledWith(
      TELEMETRY_EVENTS.FORM_VALIDATION_FAILED,
      { form_name: "login", errors: ["email_invalid_format"] },
    )
  })

  it("names an empty master key on the unclaimed form", async () => {
    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    expect(recordEvent).toHaveBeenCalledWith(
      TELEMETRY_EVENTS.FORM_VALIDATION_FAILED,
      { form_name: "login", errors: ["master_key_required"] },
    )
  })

  it("names a missing password, the one reason with no coverage before", async () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Email"), "ops@example.com")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    expect(recordEvent).toHaveBeenCalledWith(
      TELEMETRY_EVENTS.FORM_VALIDATION_FAILED,
      { form_name: "login", errors: ["password_required"] },
    )
  })

  it("separates a retired master key from a wrong one", async () => {
    // 401 is a wrong credential and 403 is a master key presented to a
    // deployment that has retired it, a distinction this screen already calls
    // load-bearing. One bucket for both would throw it away.
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Master-key sign-in has been retired." }, 403),
    )

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Master key"), "otari-mk-old")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    await waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: "master_key",
        error_code: "http_403",
      })
    })
  })

  it("keeps a maintenance freeze apart from a rejected credential", async () => {
    // A 503 the gateway wrote is a deliberate refusal rather than a fault, and
    // it is the one refusal where nothing was wrong with the credential. Under
    // one bucket with a wrong password it would read as a spike in failed
    // sign-ins every time a deployment froze for a redeploy.
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "This gateway is paused for maintenance." }, 503),
    )

    render(
      <Mounted>
        <Harness />
      </Mounted>,
    )
    await userEvent.type(screen.getByLabelText("Master key"), "otari-mk-secret")
    await userEvent.click(screen.getByRole("button", { name: "Sign in" }))

    await waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: "master_key",
        error_code: "http_503",
      })
    })
  })
})
describe("Login with a passkey", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    // A successful sign-in is remembered in localStorage, so without this the
    // next test in this block mounts already authenticated and renders no form
    // at all. The block above clears it for the same reason.
    window.localStorage.clear()
  })

  // A browser that can run the ceremony. `supportsPasskeys` is read on render,
  // so this has to be stubbed before one.
  function stubAuthenticator(get: ReturnType<typeof vi.fn>) {
    // A secure context as well as the API: `supportsPasskeys` gates on both, and
    // jsdom reports `isSecureContext` false by default.
    vi.stubGlobal("isSecureContext", true)
    vi.stubGlobal("PublicKeyCredential", function PublicKeyCredential() {})
    vi.stubGlobal("navigator", {
      ...globalThis.navigator,
      credentials: { get },
    })
  }

  function assertion() {
    return {
      id: "Y3JlZA",
      rawId: new Uint8Array([1, 2, 3]).buffer,
      type: "public-key",
      response: {
        clientDataJSON: new Uint8Array([4, 5]).buffer,
        authenticatorData: new Uint8Array([6, 7]).buffer,
        signature: new Uint8Array([8, 9]).buffer,
        userHandle: null,
      },
      getClientExtensionResults: () => ({}),
    }
  }

  function mockCeremony(verify: () => Response) {
    return vi
      .spyOn(globalThis, "fetch")
      .mockImplementation((input: RequestInfo | URL) => {
        const url = String(input)
        if (url === `${API_ROOT}/auth/webauthn/authenticate/options`) {
          return Promise.resolve(jsonResponse({ challenge: "Y2hhbGxlbmdl" }))
        }
        if (url === `${API_ROOT}/auth/webauthn/authenticate`) {
          return Promise.resolve(verify())
        }
        // Anything else the shell asks for (the build poll, say) answers
        // benignly rather than throwing: a throw here surfaces as an unhandled
        // rejection that fails whichever test happens to run next, which is a
        // failure with nothing to do with the one being written.
        return Promise.resolve(jsonResponse({}))
      })
  }

  it("blocks a password sign-in while a ceremony is still open", async () => {
    let releaseCeremony: (value: unknown) => void = () => {}
    const get = vi.fn(
      () =>
        new Promise((resolve) => {
          releaseCeremony = resolve
        }),
    )
    stubAuthenticator(get)
    const fetchMock = mockCeremony(() =>
      jsonResponse({ expires_at: "2026-09-01T00:00:00Z" }),
    )
    const user = userEvent.setup()

    render(
      <Mounted signInMethods={["passkey", "password"]}>
        <Harness />
      </Mounted>,
    )
    // The row that opens the form is disabled while a ceremony is open, so the
    // form is opened first and the ceremony started with it in view.
    await user.click(screen.getByRole("button", { name: "Sign in with email" }))
    await user.click(
      screen.getByRole("button", { name: "Sign in with a passkey" }),
    )
    await waitFor(() => expect(get).toHaveBeenCalled())

    // The ceremony is open. Fill the form and submit it anyway.
    await user.type(screen.getByLabelText("Email"), "operator@example.com")
    await user.type(screen.getByLabelText("Password"), "a-real-password")
    expect(screen.getByRole("button", { name: "Sign in" })).toBeDisabled()
    await user.keyboard("{Enter}")

    expect(
      fetchMock.mock.calls.some(
        ([url]) => String(url) === `${API_ROOT}/auth/session`,
      ),
    ).toBe(false)

    releaseCeremony(assertion())
  })

  it("is not offered when the gateway does not publish the method", () => {
    stubAuthenticator(vi.fn())
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )
    expect(
      screen.queryByRole("button", { name: "Sign in with a passkey" }),
    ).not.toBeInTheDocument()
  })

  it("is not offered in a browser that cannot run the ceremony", () => {
    vi.stubGlobal("PublicKeyCredential", undefined)
    render(
      <Mounted signInMethods={["password", "passkey"]}>
        <Harness />
      </Mounted>,
    )
    // Published by the gateway, but the button would be a dead end here.
    expect(
      screen.queryByRole("button", { name: "Sign in with a passkey" }),
    ).not.toBeInTheDocument()
    // The form it sits beside is unaffected.
    expect(screen.getByLabelText("Email")).toBeInTheDocument()
  })

  it("signs in and leaves the password form in place beside it", async () => {
    const get = vi.fn().mockResolvedValue(assertion())
    stubAuthenticator(get)
    mockCeremony(() =>
      jsonResponse({
        expires_at: "2026-08-25T10:00:00Z",
        user_id: "11111111-1111-1111-1111-111111111111",
        active_organization_id: "22222222-2222-2222-2222-222222222222",
      }),
    )
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["password", "passkey"]}>
        <Harness />
      </Mounted>,
    )

    // Additive: the passkey never replaces the credential form, which is one
    // row away rather than gone.
    expect(
      screen.getByRole("button", { name: "Sign in with email" }),
    ).toBeInTheDocument()
    await user.click(
      screen.getByRole("button", { name: "Sign in with a passkey" }),
    )

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()
    expect(get).toHaveBeenCalled()
  })

  it("reports the gateway's refusal without signing in", async () => {
    stubAuthenticator(vi.fn().mockResolvedValue(assertion()))
    mockCeremony(() =>
      jsonResponse({ detail: "That passkey did not sign you in" }, 401),
    )
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["password", "passkey"]}>
        <Harness />
      </Mounted>,
    )

    await user.click(
      screen.getByRole("button", { name: "Sign in with a passkey" }),
    )

    expect(
      await screen.findByText("That passkey did not sign you in"),
    ).toBeInTheDocument()
    expect(screen.queryByText("SIGNED IN")).not.toBeInTheDocument()
  })

  it("says nothing when the prompt is dismissed", async () => {
    const get = vi
      .fn()
      .mockRejectedValue(new DOMException("denied", "NotAllowedError"))
    stubAuthenticator(get)
    mockCeremony(() => jsonResponse({}, 200))
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["password", "passkey"]}>
        <Harness />
      </Mounted>,
    )

    await user.click(
      screen.getByRole("button", { name: "Sign in with a passkey" }),
    )

    await waitFor(() => expect(get).toHaveBeenCalled())
    // Pressing Escape is a decision, not a refused credential, so the screen
    // returns to its resting state with nothing said.
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Sign in with a passkey" }),
      ).toBeInTheDocument(),
    )
    expect(screen.queryByText(/did not sign you in/)).not.toBeInTheDocument()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  // The sign-in funnel landed while this branch was in flight, so the passkey
  // path has to report into it too or a whole authentication method is missing
  // from the one place sign-in success is measurable.
  describe("the telemetry it records", () => {
    beforeEach(() => {
      resetTelemetrySpy()
    })

    it("names the method on a success", async () => {
      const get = vi.fn().mockResolvedValue(assertion())
      stubAuthenticator(get)
      mockCeremony(() => jsonResponse({ expires_at: "2026-09-01T00:00:00Z" }))
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["passkey", "password"]}>
          <Harness />
        </Mounted>,
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with a passkey" }),
      )

      expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_SUCCESS, {
        authentication_method: "passkey",
      })
    })

    it("records a refusal with the gateway's status and none of its wording", async () => {
      const get = vi.fn().mockResolvedValue(assertion())
      stubAuthenticator(get)
      mockCeremony(() =>
        jsonResponse({ detail: "That passkey did not sign you in" }, 401),
      )
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["passkey", "password"]}>
          <Harness />
        </Mounted>,
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with a passkey" }),
      )

      await waitFor(() =>
        expect(recordEvent).toHaveBeenCalledWith(
          TELEMETRY_EVENTS.LOGIN_FAILED,
          {
            authentication_method: "passkey",
            error_code: "http_401",
          },
        ),
      )
    })

    it("counts a dismissed prompt as its own outcome", async () => {
      // Neither silence nor a generic failure: it is the most common way this
      // button ends, and both alternatives misreport it.
      const get = vi
        .fn()
        .mockRejectedValue(new DOMException("dismissed", "NotAllowedError"))
      stubAuthenticator(get)
      mockCeremony(() => jsonResponse({}))
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["passkey", "password"]}>
          <Harness />
        </Mounted>,
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with a passkey" }),
      )

      await waitFor(() =>
        expect(recordEvent).toHaveBeenCalledWith(
          TELEMETRY_EVENTS.LOGIN_FAILED,
          {
            authentication_method: "passkey",
            error_code: "passkey_cancelled",
          },
        ),
      )
    })
  })

  describe("OAuth sign-in", () => {
    const realLocation = window.location
    // `window.location.assign` is not implemented in jsdom, and the whole point
    // of the success path is that it leaves the page, so it is stubbed and
    // asserted on rather than allowed to run.
    function stubNavigation(route = "/") {
      const assign = vi.fn()
      Object.defineProperty(window, "location", {
        configurable: true,
        value: { ...window.location, ...routeLocation(route), assign },
      })
      return assign
    }

    afterEach(() => {
      window.sessionStorage.clear()
      Object.defineProperty(window, "location", {
        configurable: true,
        value: realLocation,
      })
    })

    it("offers one button per provider the gateway publishes, and none otherwise", () => {
      const { rerender } = render(
        <Mounted signInMethods={["password"]}>
          <Harness />
        </Mounted>,
      )
      // A deployment that registered no OAuth client carries no affordance at
      // all: absent rather than disabled. The company row is excluded from
      // this match: it carries no such gate and is offered regardless.
      expect(
        screen.queryByRole("button", {
          name: /^Sign in with (?!your company\b)/,
        }),
      ).not.toBeInTheDocument()

      rerender(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )
      expect(
        screen.getByRole("button", { name: "Sign in with Google" }),
      ).toBeInTheDocument()
      // GitHub is configured on some deployment, just not this one.
      expect(
        screen.queryByRole("button", { name: "Sign in with GitHub" }),
      ).not.toBeInTheDocument()
    })

    it("skips a provider this dashboard has no name for", () => {
      // The gateway's provider vocabulary is open, so a bootstrap may carry a
      // connection an overlay bound. Rendering it would produce a button with
      // no label rather than a sign-in.
      render(
        <Mounted
          signInMethods={["password"]}
          oauthProviders={["google", "acme-oidc"]}
        >
          <Harness />
        </Mounted>,
      )
      expect(
        screen.getAllByRole("button", {
          name: /^Sign in with (Google|GitHub|acme-oidc)$/,
        }),
      ).toHaveLength(1)
    })

    it("says a provider sign-in accepts the published terms, and carries the acceptance", async () => {
      // A provider sign-in can create the account, so the notice under the ways
      // in is what the press accepts; no second terms page follows.
      const assign = stubNavigation()
      vi.spyOn(globalThis, "fetch").mockResolvedValue(
        jsonResponse({
          authorization_url: "https://accounts.google.com/o/oauth2/v2/auth?x=1",
          state: "the-state",
        }),
      )
      const user = userEvent.setup()

      render(
        <Mounted
          signInMethods={["password"]}
          oauthProviders={["google"]}
          termsUrl="https://otari.example.com/terms"
        >
          <Harness />
        </Mounted>,
      )
      expect(
        screen.getByText(/By continuing, you agree to the/),
      ).toBeInTheDocument()
      expect(
        screen.getByRole("link", { name: "Terms of Service" }),
      ).toHaveAttribute("href", "https://otari.example.com/terms")
      await user.click(
        screen.getByRole("button", { name: "Sign in with Google" }),
      )

      await waitFor(() => expect(assign).toHaveBeenCalled())
      expect(window.sessionStorage.getItem("otari.oauth.terms-accepted")).toBe(
        "true",
      )
    })

    it("shows no terms notice and claims no acceptance where none are published", async () => {
      const assign = stubNavigation()
      window.sessionStorage.setItem("otari.oauth.terms-accepted", "true")
      vi.spyOn(globalThis, "fetch").mockResolvedValue(
        jsonResponse({
          authorization_url: "https://accounts.google.com/o/oauth2/v2/auth?x=1",
          state: "the-state",
        }),
      )
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )
      expect(screen.queryByText(/you agree to the/)).toBeNull()
      await user.click(
        screen.getByRole("button", { name: "Sign in with Google" }),
      )

      await waitFor(() => expect(assign).toHaveBeenCalled())
      expect(
        window.sessionStorage.getItem("otari.oauth.terms-accepted"),
      ).toBeNull()
    })

    it("frees the sign-in screen when Back restores it from the provider", async () => {
      const assign = stubNavigation()
      vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
        jsonResponse({
          authorization_url: "https://accounts.google.com/o/oauth2/v2/auth?x=1",
          state: "the-state",
        }),
      )
      const user = userEvent.setup()
      render(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )
      const provider = screen.getByRole("button", {
        name: "Sign in with Google",
      })
      await user.click(provider)
      await waitFor(() => expect(assign).toHaveBeenCalled())

      pageShow(false)
      expect(provider).toHaveAccessibleName("Redirecting…")
      pageShow(true)
      expect(provider).toHaveAccessibleName("Sign in with Google")
      await user.click(provider)
      await waitFor(() => expect(assign).toHaveBeenCalledTimes(2))
    })

    it("stores the state the gateway minted, then leaves for the provider", async () => {
      const assign = stubNavigation()
      const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
        jsonResponse({
          authorization_url: "https://accounts.google.com/o/oauth2/v2/auth?x=1",
          state: "the-state",
        }),
      )
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with Google" }),
      )

      await waitFor(() => expect(assign).toHaveBeenCalled())
      expect(fetchMock.mock.calls[0]?.[0]).toBe(
        `${API_ROOT}/auth/oauth/google/authorize`,
      )
      // Stored *before* the navigation, or the callback would have nothing to
      // compare the returned state against.
      expect(window.sessionStorage.getItem("otari.oauth.state")).toBe(
        "the-state",
      )
      expect(assign).toHaveBeenCalledWith(
        "https://accounts.google.com/o/oauth2/v2/auth?x=1",
      )
      // Nothing has succeeded yet: the callback records the outcome.
      expect(recordEvent).not.toHaveBeenCalledWith(
        TELEMETRY_EVENTS.LOGIN_SUCCESS,
        expect.anything(),
      )
    })

    it("remembers the link the sign-in screen stood in for, to return to it", async () => {
      // `DeploymentRoot` renders this screen in place of the page a signed-out
      // visitor asked for, so the route here is that page.
      const assign = stubNavigation("/organization/billing")
      vi.spyOn(globalThis, "fetch").mockResolvedValue(
        jsonResponse({
          authorization_url: "https://accounts.google.com/o/oauth2/v2/auth?x=1",
          state: "the-state",
        }),
      )
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with Google" }),
      )

      await waitFor(() => expect(assign).toHaveBeenCalled())
      expect(window.sessionStorage.getItem("otari.oauth.return-route")).toBe(
        "/organization/billing",
      )
    })

    it("does not let a password submit while an OAuth redirect is still in flight", async () => {
      const assign = stubNavigation()
      let releaseAuthorize: (value: Response) => void = () => {}
      const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(
        () =>
          new Promise<Response>((resolve) => {
            releaseAuthorize = resolve
          }),
      )
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with email" }),
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with Google" }),
      )
      await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1))

      // The redirect has not happened yet. Fill the form and submit it anyway.
      await user.type(screen.getByLabelText("Email"), "operator@example.com")
      await user.type(screen.getByLabelText("Password"), "a-real-password")
      expect(screen.getByRole("button", { name: /Sign in$/ })).toBeDisabled()
      await user.keyboard("{Enter}")

      expect(
        fetchMock.mock.calls.some(
          ([url]) => String(url) === `${API_ROOT}/auth/session`,
        ),
      ).toBe(false)
      expect(assign).not.toHaveBeenCalled()

      releaseAuthorize(
        jsonResponse({ authorization_url: "https://example.test", state: "s" }),
      )
    })

    it("renders the gateway's refusal beside the form, and does not navigate", async () => {
      const assign = stubNavigation()
      vi.spyOn(globalThis, "fetch").mockResolvedValue(
        jsonResponse({ detail: "Google sign-in is not configured." }, 503),
      )
      const user = userEvent.setup()

      render(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )
      await user.click(
        screen.getByRole("button", { name: "Sign in with Google" }),
      )

      expect(
        await screen.findByText("Google sign-in is not configured."),
      ).toBeInTheDocument()
      expect(assign).not.toHaveBeenCalled()
      expect(window.sessionStorage.getItem("otari.oauth.state")).toBeNull()
      expect(
        window.sessionStorage.getItem("otari.oauth.return-route"),
      ).toBeNull()
      await waitFor(() =>
        expect(recordEvent).toHaveBeenCalledWith(
          TELEMETRY_EVENTS.LOGIN_FAILED,
          {
            authentication_method: "google",
            error_code: "http_503",
          },
        ),
      )
    })
  })

  describe("Company sign-in (SSO)", () => {
    it("renders the SSO row last, after the provider, passkey and credential rows", () => {
      render(
        <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
          <Harness />
        </Mounted>,
      )

      const methodButtons = screen
        .getAllByRole("button")
        .filter((button) => /^Sign in with/.test(button.textContent ?? ""))

      expect(methodButtons.at(-1)).toHaveTextContent(
        "Sign in with your company (SSO)",
      )
    })

    it("is offered on a deployment that configures no OAuth provider and no passkey", () => {
      render(
        <Mounted signInMethods={["master_key"]}>
          <Harness />
        </Mounted>,
      )

      expect(
        screen.getByRole("button", {
          name: "Sign in with your company (SSO)",
        }),
      ).toBeInTheDocument()
    })
  })
})

describe("Login, provider first", () => {
  it("folds the typed credential behind a row while a provider is offered", () => {
    render(
      <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
        <Harness />
      </Mounted>,
    )

    expect(
      screen.getByRole("button", { name: "Sign in with Google" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Sign in with email" }),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText("Email")).toBeNull()
  })

  it("opens it in place, focuses the address, and keeps the provider", async () => {
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
        <Harness />
      </Mounted>,
    )

    await user.click(screen.getByRole("button", { name: "Sign in with email" }))

    expect(screen.getByLabelText("Email")).toHaveFocus()
    expect(
      screen.queryByRole("button", { name: "Sign in with email" }),
    ).toBeNull()
    // Stacked, with the full label, as the card draws it: unlike sign-up, the
    // sign-in card does not shrink its provider rows when the form opens.
    expect(
      screen.getByRole("button", { name: "Sign in with Google" }),
    ).toHaveTextContent(/^Sign in with Google$/)
  })

  it("shows the form straight away, unfocused, when there is no other way in", () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    expect(screen.getByLabelText("Email")).toBeInTheDocument()
    expect(screen.getByLabelText("Email")).not.toHaveFocus()
    expect(
      screen.queryByRole("button", { name: "Sign in with email" }),
    ).toBeNull()
  })

  it("names the folded row for the credential it opens", () => {
    render(
      <Mounted signInMethods={["master_key"]} oauthProviders={["github"]}>
        <Harness />
      </Mounted>,
    )

    expect(
      screen.getByRole("button", { name: "Sign in with master key" }),
    ).toBeInTheDocument()
  })

  it("says a provider could not start under the provider rows, not beside a field", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Google sign-in is not configured." }, 503),
    )
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
        <Harness />
      </Mounted>,
    )
    await user.click(screen.getByRole("button", { name: "Sign in with email" }))

    await user.click(
      screen.getByRole("button", { name: "Sign in with Google" }),
    )

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Google sign-in is not configured.")
    // Not attached to the password field, which did nothing wrong.
    expect(screen.getByLabelText("Password")).not.toHaveAttribute(
      "aria-invalid",
      "true",
    )
    const rows = screen.getByRole("button", { name: "Sign in with Google" })
    expect(
      rows.compareDocumentPosition(alert) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it("keeps the provider's fill while it redirects, and blocks a second press", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(
      () => new Promise<Response>(() => {}),
    )
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["password"]} oauthProviders={["google"]}>
        <Harness />
      </Mounted>,
    )

    await user.click(
      screen.getByRole("button", { name: "Sign in with Google" }),
    )

    const pressed = await screen.findByRole("button", { name: "Redirecting…" })
    // `isDisabled` would land on the product's refused treatment; a redirect in
    // flight is working, so the press is blocked by hand and the group says so.
    expect(pressed).not.toBeDisabled()
    expect(pressed).toHaveClass("pointer-events-none")
    expect(pressed.parentElement).toHaveAttribute("aria-busy", "true")
  })
  it("offers the company row where the deployment serves organization SSO", () => {
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    expect(
      screen.getByRole("button", { name: "Sign in with your company (SSO)" }),
    ).toBeInTheDocument()
  })

  it("draws no company row where the deployment has organization SSO off", () => {
    // The routes behind the row are not mounted there, so pressing it could
    // only produce a 404. The sign-in screen renders before any surface gate,
    // which is why it reads `organization_oidc_enabled` rather than the surface list.
    render(
      <Mounted signInMethods={["password"]} organizationOidcEnabled={false}>
        <Harness />
      </Mounted>,
    )

    expect(
      screen.queryByRole("button", { name: "Sign in with your company (SSO)" }),
    ).not.toBeInTheDocument()
  })
})

describe("Login, opened on an app approval", () => {
  const APPROVAL =
    "/oauth/authorize?client_id=otari-cli&redirect_uri=http%3A%2F%2F127.0.0.1%2Fcallback&response_type=code&state=abc123"

  // The screen asks the public app endpoint for the name the consent page will
  // show, and the sign-in itself posts elsewhere, so the stand-in answers by
  // path. `null` stands for a gateway that does not know this client at all.
  function answerNetwork(appName: string | null) {
    return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input).includes("/oauth/apps/clients")) {
        return appName === null
          ? new Response(JSON.stringify({ detail: "Unknown app" }), {
              status: 404,
              headers: { "Content-Type": "application/json" },
            })
          : jsonResponse({ name: appName })
      }
      return jsonResponse({ expires_at: "2026-07-30T00:00:00Z" })
    })
  }

  beforeEach(() => {
    window.history.replaceState(null, "", APPROVAL)
    window.localStorage.clear()
  })

  afterEach(() => {
    window.history.replaceState(null, "", "/")
    vi.restoreAllMocks()
  })

  it("says which app the sign-in is for", async () => {
    answerNetwork("Otari CLI")
    render(
      <Mounted signInMethods={["password"]} mail="delivers" openSignup>
        <Login />
      </Mounted>,
    )

    expect(
      await screen.findByText("Sign in to approve Otari CLI."),
    ).toBeInTheDocument()
  })

  it("still says what is happening where the gateway does not know the app", async () => {
    const fetchMock = answerNetwork(null)
    render(
      <Mounted signInMethods={["password"]} mail="delivers" openSignup>
        <Login />
      </Mounted>,
    )

    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    expect(screen.getByText("Sign in to approve this app.")).toBeInTheDocument()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("hands the approval to sign-up, so a new account finishes where it started", () => {
    answerNetwork("Otari CLI")
    render(
      <Mounted signInMethods={["password"]} mail="delivers" openSignup>
        <Login />
      </Mounted>,
    )

    expect(
      screen.getByRole("link", { name: /Create an account/ }),
    ).toHaveAttribute(
      "href",
      `/signup?returnTo=${encodeURIComponent(APPROVAL)}`,
    )
  })

  it("sends an invitee to sign-up with their address and the way back", () => {
    // The sign-in screen renders at the invitation's own URL, so "create an
    // account" has to come back here. The token rides in the fragment and must
    // not reach the query, which a browser does send.
    window.history.replaceState(null, "", "/accept-invitation#token=shared.abc")
    rememberSignInAddress("ada@example.com")
    answerNetwork("Otari CLI")
    render(
      <Mounted signInMethods={["password"]} mail="delivers" openSignup>
        <Login />
      </Mounted>,
    )

    const href = screen
      .getByRole("link", { name: /Create an account/ })
      .getAttribute("href")
    expect(href).toContain(
      `returnTo=${encodeURIComponent("/accept-invitation")}`,
    )
    expect(href).toContain(`email=${encodeURIComponent("ada@example.com")}`)
    expect(href).not.toContain("token")
  })

  it("leaves a plain sign-in on the plain sign-up page", () => {
    window.history.replaceState(null, "", "/")
    answerNetwork("Otari CLI")
    render(
      <Mounted signInMethods={["password"]} mail="delivers" openSignup>
        <Login />
      </Mounted>,
    )

    expect(
      screen.getByRole("link", { name: /Create an account/ }),
    ).toHaveAttribute("href", "/signup")
    expect(screen.getByText("One account for every model.")).toBeInTheDocument()
  })
})

describe("Login, after an abandoned sign-up", () => {
  const APPROVAL =
    "/oauth/authorize?client_id=otari-cli&redirect_uri=http%3A%2F%2F127.0.0.1%2Fcallback&state=abc123"

  beforeEach(() => {
    window.history.replaceState(null, "", "/")
    window.localStorage.clear()
  })

  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("lands a later normal sign-in on the home page, not the abandoned approval", async () => {
    // The visitor started signing up for an approval and never confirmed the
    // address. The page they were going to must not decide where this
    // unrelated sign-in ends.
    rememberReturnTo(`/signup?returnTo=${encodeURIComponent(APPROVAL)}`)
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ expires_at: "2026-07-30T00:00:00Z" }),
    )
    const user = userEvent.setup()
    render(
      <Mounted signInMethods={["password"]}>
        <Harness />
      </Mounted>,
    )

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Sign in" }))

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()
    expect(currentRoute()).toBe("/")
    expect(readReturnTo()).toBe("")
  })
})
