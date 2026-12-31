import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { AuthProvider } from "@/features/auth/AuthContext"
import { SignupPage } from "@/features/auth/SignupPage"
import { readSignInAddress } from "@/features/auth/signInAddress"
import { readReturnTo } from "@/features/auth/signupReturn"
import { ApiError, apiFetch } from "@/shared/api/client"
import { currentRoute } from "@/shared/helpers/appLocation"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { ThemeProvider } from "@/shared/hooks/useTheme"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { bootstrap } from "@/tests/fixtures"
import { pageShow } from "@/tests/pageShow"
import { recordEvent, resetTelemetrySpy } from "@/tests/telemetry"

// The network boundary, not the hooks: the real hooks, their query keys, and
// the mutation state the page branches on all stay live.
vi.mock("@/shared/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/shared/api/client")>()
  return { ...actual, apiFetch: vi.fn() }
})

// The telemetry seam, replaced the way a superset build's alias replaces it: the
// base module records nothing, so the funnel is only observable through a
// stand-in.
vi.mock("@/shared/telemetry/overlayTelemetry", async () => {
  const { telemetrySpy } = await import("@/tests/telemetry")
  return { useTelemetry: vi.fn(() => telemetrySpy) }
})

function renderPage(
  route = "/signup",
  deployment: {
    openSignup?: boolean
    termsUrl?: string | null
    privacyUrl?: string | null
    oauthProviders?: string[]
    ipConsentProviders?: string[]
  } = {},
) {
  const client = new QueryClient({
    defaultOptions: { mutations: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <DeploymentProvider
        value={bootstrap({
          open_signup: deployment.openSignup ?? false,
          terms_url: deployment.termsUrl ?? null,
          privacy_url: deployment.privacyUrl ?? null,
          oauth_providers: deployment.oauthProviders ?? [],
          ip_consent_providers: deployment.ipConsentProviders ?? [],
        })}
      >
        <ThemeProvider>
          <AuthProvider>
            <SignupPage route={route} />
          </AuthProvider>
        </ThemeProvider>
      </DeploymentProvider>
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  vi.clearAllMocks()
  resetTelemetrySpy()
  window.history.replaceState(null, "", "/")
  window.sessionStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
  window.history.replaceState(null, "", "/")
})

vi.mock("@/features/auth/overlayPublicAuthFields", () => ({
  PublicAuthFields: ({ page, isBusy }: { page: string; isBusy: boolean }) => (
    <p>{`fields for ${page}, ${isBusy ? "busy" : "idle"}`}</p>
  ),
}))

describe("SignupPage", () => {
  it("renders the edition's own fields ahead of the address", () => {
    renderPage()

    expect(screen.getByText("fields for signup, idle")).toBeInTheDocument()
  })

  it("claims the identity and lands on the check-email page", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
    const [path, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(path).toBe("/auth/signup")
    expect(JSON.parse(String(init?.body))).toEqual({
      email: "ada@example.com",
      password: "correct-horse",
    })
    // The address, never the password, goes on to the check-email page.
    expect(readSignInAddress()).toBe("ada@example.com")
    expect(Object.values({ ...window.sessionStorage })).not.toContain(
      "correct-horse",
    )
  })

  it("signs an invited address straight in, with no verification email", async () => {
    vi.mocked(apiFetch).mockResolvedValue({
      message: "…",
      verified: true,
    } as never)
    const session = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response("{}", { status: 200 }))
    const user = userEvent.setup()
    renderPage("/signup?email=ada%40example.com&invite=tok")

    expect(screen.getByLabelText("Email")).toHaveValue("ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/")
    })
    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toMatchObject({
      email: "ada@example.com",
      invite: "tok",
    })
    expect(String(session.mock.calls[0]?.[0])).toContain("/auth/session")
    session.mockRestore()
  })

  it("sends an invited address to sign in when the session cannot start", async () => {
    vi.mocked(apiFetch).mockResolvedValue({
      message: "…",
      verified: true,
    } as never)
    const session = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValue(new TypeError("offline"))
    const user = userEvent.setup()
    renderPage("/signup?email=ada%40example.com&invite=tok")

    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/")
    })
    expect(readSignInAddress()).toBe("ada@example.com")
    expect(
      recordEvent.mock.calls.filter(
        ([name]) => name === TELEMETRY_EVENTS.SIGNUP_SUCCESS,
      ),
    ).toEqual([
      [
        TELEMETRY_EVENTS.SIGNUP_SUCCESS,
        { authentication_method: "password", requires_verification: false },
      ],
    ])
    session.mockRestore()
  })

  it("reads as registration where signup is open", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup", { openSignup: true })

    expect(
      screen.getByRole("heading", { name: "Create your account" }),
    ).toBeInTheDocument()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
  })

  it("shows no terms notice on a deployment that published none", () => {
    renderPage()

    expect(screen.queryByText(/you agree to the/)).toBeNull()
    expect(screen.queryByRole("checkbox")).toBeNull()
  })

  it("links no privacy policy on a deployment that published only terms", () => {
    renderPage("/signup", { termsUrl: "https://otari.example.com/terms" })

    expect(
      screen.getByText(/By claiming your account, you agree to the/),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Privacy Policy" })).toBeNull()
  })

  it("records the acceptance with the press", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup", { termsUrl: "https://otari.example.com/terms" })

    expect(screen.queryByRole("checkbox")).toBeNull()
    expect(
      screen.getByRole("link", { name: "Terms of Service" }),
    ).toHaveAttribute("href", "https://otari.example.com/terms")
    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toEqual({
      email: "ada@example.com",
      password: "correct-horse",
      terms_accepted: true,
    })
  })

  it("offers the IP consent box unchecked, and sends no consent until it is checked", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup", { ipConsentProviders: ["openai"] })

    const box = screen.getByRole("checkbox", {
      name: "To use OpenAI models, I agree that this service stores my IP address and the country it comes from.",
    })
    expect(box).not.toBeChecked()
    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toEqual({
      email: "ada@example.com",
      password: "correct-horse",
    })
  })

  it("sends the consent when the IP consent box is checked", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup", { ipConsentProviders: ["openai"] })

    await user.click(screen.getByRole("checkbox", { name: /OpenAI models/ }))
    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toEqual({
      email: "ada@example.com",
      password: "correct-horse",
      ip_consent: true,
    })
  })

  it("links the privacy policy to read where both are published", () => {
    renderPage("/signup", {
      termsUrl: "https://otari.example.com/terms",
      privacyUrl: "https://otari.example.com/privacy",
    })

    expect(
      screen.getByRole("link", { name: "Terms of Service" }),
    ).toHaveAttribute("href", "https://otari.example.com/terms")
    const privacy = screen.getByRole("link", { name: "Privacy Policy" })
    expect(privacy).toHaveAttribute("href", "https://otari.example.com/privacy")
    expect(privacy).toHaveAttribute("target", "_blank")
    expect(
      screen.getByText(/See how we handle your data in the/),
    ).toBeInTheDocument()
  })

  it("shows a password problem in the field's own message line", async () => {
    const user = userEvent.setup()
    renderPage()
    // The hint and the too-short message share their words, so the check is
    // that the line is still one line once the field turns invalid.
    const description = "At least 8 characters."
    expect(screen.getAllByText(description)).toHaveLength(1)

    await user.type(screen.getByLabelText("Password"), "short")

    expect(screen.getAllByText(description)).toHaveLength(1)
    expect(screen.getByLabelText("Password")).toHaveAttribute(
      "aria-invalid",
      "true",
    )
  })

  it("refuses a password the gateway would refuse, without asking it", async () => {
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "short")

    expect(
      await screen.findByText("At least 8 characters."),
    ).toBeInTheDocument()
    expect(apiFetch).not.toHaveBeenCalled()
  })

  it("keeps its fill, blocks the press and says it is busy while the claim is out", async () => {
    let release!: () => void
    vi.mocked(apiFetch).mockReturnValue(
      new Promise((resolve) => {
        release = () => resolve({ message: "…" } as never)
      }),
    )
    const user = userEvent.setup()
    const { container } = renderPage()
    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")

    await user.click(screen.getByRole("button", { name: "Claim account" }))

    const pending = await screen.findByRole("button", {
      name: "Claiming account…",
    })
    // Not disabled, which would dim it to the refused treatment.
    expect(pending).not.toBeDisabled()
    expect(pending).toHaveClass("pointer-events-none")
    expect(container.querySelector("form")).toHaveAttribute("aria-busy", "true")
    release()
  })

  it("shows the gateway's own refusal and stays on the form", async () => {
    vi.mocked(apiFetch).mockRejectedValue(
      new ApiError(503, "Outgoing mail is not configured on this deployment."),
    )
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    expect(
      await screen.findByText(
        "Outgoing mail is not configured on this deployment.",
      ),
    ).toBeInTheDocument()
    // No navigation: the page only leaves for #/check-email on a success.
    expect(currentRoute()).toBe("/")
  })
})

describe("the telemetry the signup page records", () => {
  it("records the attempt and then the claim it produced", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.SIGNUP_STARTED, {
      authentication_method: "password",
    })
    await vi.waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(
        TELEMETRY_EVENTS.SIGNUP_SUCCESS,
        // Always verification-bound: this endpoint is enumeration-safe, so the
        // page reads nothing back and neither does this.
        { authentication_method: "password", requires_verification: true },
      )
    })
  })

  it("records a refused claim under its status, not its message", async () => {
    vi.mocked(apiFetch).mockRejectedValue(
      new ApiError(503, "Outgoing mail is not configured on this deployment."),
    )
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    await vi.waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.SIGNUP_FAILED, {
        authentication_method: "password",
        status: 503,
      })
    })
  })

  it("records nothing for a form its own button will not submit", async () => {
    // This page validates by disabling the submit rather than by refusing one,
    // so there is no moment at which a validation failure could be recorded and
    // none is manufactured. `FORM_VALIDATION_FAILED` comes from the sign-in
    // screen, which keeps its button live on purpose.
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "short")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    expect(recordEvent).not.toHaveBeenCalled()
  })

  it("prefills the invited address, read-only, and claims that one", async () => {
    // The address is the invitation's, not the visitor's to choose: another one
    // has nothing to claim, and signup answers the same enumeration-safe
    // sentence either way, so an editable field would fail silently.
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup?email=ada%40example.com")

    const emailField = screen.getByLabelText("Email")
    expect(emailField).toHaveValue("ada@example.com")
    expect(emailField).toHaveAttribute("readonly")

    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body)).email).toBe("ada@example.com")
  })

  it("offers the plain form to anyone who needs another address", () => {
    // The way out of the read-only field, so a prefill that is wrong for this
    // visitor is not a dead end of its own.
    renderPage("/signup?email=ada%40example.com")

    expect(
      screen.getByRole("link", { name: "Claim a different address instead" }),
    ).toHaveAttribute("href", "/signup")
  })

  it("asks for the address when the link carries none", () => {
    renderPage()

    const emailField = screen.getByLabelText("Email")
    expect(emailField).toHaveValue("")
    expect(emailField).not.toHaveAttribute("readonly")
    expect(
      screen.queryByRole("link", { name: "Claim a different address instead" }),
    ).toBeNull()
  })
})

describe("OAuth first", () => {
  const realLocation = window.location

  function stubNavigation() {
    const assign = vi.fn()
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { ...window.location, assign, hash: "" },
    })
    return assign
  }

  function jsonResponse(body: unknown, status = 200) {
    return new Response(JSON.stringify(body), {
      status,
      headers: { "content-type": "application/json" },
    })
  }

  const open = { openSignup: true, oauthProviders: ["github", "google"] }

  afterEach(() => {
    window.sessionStorage.clear()
    Object.defineProperty(window, "location", {
      configurable: true,
      value: realLocation,
    })
  })

  it("folds the address form behind a row while a provider is offered", () => {
    renderPage("/signup", open)

    expect(
      screen.getByRole("button", { name: "Sign up with GitHub" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Sign up with Google" }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Sign up with email" }),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText("Email")).toBeNull()
    expect(screen.queryByLabelText("Password")).toBeNull()
  })

  it("opens the form in place, keeps the providers, and focuses the address", async () => {
    const user = userEvent.setup()
    renderPage("/signup", open)

    await user.click(screen.getByRole("button", { name: "Sign up with email" }))

    expect(screen.getByLabelText("Email")).toHaveFocus()
    expect(screen.getByLabelText("Password")).toBeInTheDocument()
    // The row that opened it is gone and the providers are still there, now as
    // the two-up pair labelled with the provider alone.
    expect(
      screen.queryByRole("button", { name: "Sign up with email" }),
    ).toBeNull()
    expect(
      screen.getByRole("button", { name: "Sign up with GitHub" }),
    ).toHaveTextContent(/^GitHub$/)
  })

  it("offers neither the folded row nor a provider on a closed deployment", () => {
    // OAuth on a closed deployment only admits an address already on the
    // roster, so it is not a way to sign up and the page is the plain form.
    renderPage("/signup", { oauthProviders: ["github", "google"] })

    expect(screen.queryByRole("button", { name: /Sign up with/ })).toBeNull()
    expect(screen.getByLabelText("Email")).toBeInTheDocument()
  })

  it("shows the form straight away when no provider is configured", () => {
    renderPage("/signup", { openSignup: true })

    expect(screen.queryByRole("button", { name: /Sign up with/ })).toBeNull()
    expect(screen.getByLabelText("Email")).toBeInTheDocument()
    expect(screen.getByLabelText("Email")).not.toHaveFocus()
  })

  it("opens the form for a link that names an invited address", () => {
    renderPage("/signup?email=ada%40example.com", open)

    expect(screen.getByLabelText("Email")).toHaveValue("ada@example.com")
    expect(screen.getByLabelText("Email")).not.toHaveFocus()
  })

  it("stores the state the gateway minted, then leaves for the provider", async () => {
    const assign = stubNavigation()
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        authorization_url: "https://github.com/login/oauth/authorize?x=1",
        state: "the-state",
      }),
    )
    const user = userEvent.setup()
    renderPage("/signup", open)

    await user.click(
      screen.getByRole("button", { name: "Sign up with GitHub" }),
    )

    await vi.waitFor(() => expect(assign).toHaveBeenCalled())
    expect(fetchMock.mock.calls[0]?.[0]).toBe(
      "/api/v1/auth/oauth/github/authorize",
    )
    expect(window.sessionStorage.getItem("otari.oauth.state")).toBe("the-state")
    // Home, not back to this form: a model chosen on the catalog reopens there.
    expect(window.sessionStorage.getItem("otari.oauth.return-route")).toBe("/")
    expect(assign).toHaveBeenCalledWith(
      "https://github.com/login/oauth/authorize?x=1",
    )
    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.SIGNUP_STARTED, {
      authentication_method: "github",
    })
    // Nothing has succeeded yet: the callback page records the outcome.
    expect(recordEvent).not.toHaveBeenCalledWith(
      TELEMETRY_EVENTS.SIGNUP_SUCCESS,
      expect.anything(),
    )
  })

  it("frees the page when Back restores it from the provider", async () => {
    const assign = stubNavigation()
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        authorization_url: "https://github.com/login/oauth/authorize?x=1",
        state: "the-state",
      }),
    )
    const user = userEvent.setup()
    renderPage("/signup", open)
    const provider = screen.getByRole("button", { name: "Sign up with GitHub" })
    await user.click(provider)
    await vi.waitFor(() => expect(assign).toHaveBeenCalled())

    const email = screen.getByRole("button", { name: "Sign up with email" })

    pageShow(false)
    expect(provider).toHaveAccessibleName("Redirecting…")
    expect(email).toBeDisabled()
    pageShow(true)
    expect(provider).toHaveAccessibleName("Sign up with GitHub")
    expect(email).toBeEnabled()
  })

  it("keeps the approval when Back restores the page from a provider", async () => {
    const assign = stubNavigation()
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        authorization_url: "https://github.com/login/oauth/authorize?x=1",
        state: "the-state",
      }),
    )
    const user = userEvent.setup()
    const approval = "/oauth/authorize?client_id=otari-cli"
    renderPage(`/signup?returnTo=${encodeURIComponent(approval)}`, open)

    await user.click(
      screen.getByRole("button", { name: "Sign up with GitHub" }),
    )
    await vi.waitFor(() => expect(assign).toHaveBeenCalled())
    expect(readReturnTo()).toBe("")
    pageShow(true)

    expect(readReturnTo()).toBe(approval)
  })

  it("puts the notice under the last way in, providers enabled", async () => {
    // A provider sign-up creates the account just as the form does, so the
    // notice covers the providers too.
    const user = userEvent.setup()
    renderPage("/signup", {
      ...open,
      termsUrl: "https://otari.example.com/terms",
    })

    expect(
      screen.getByRole("button", { name: "Sign up with Google" }),
    ).toBeEnabled()
    expect(
      screen.getByRole("button", { name: "Sign up with GitHub" }),
    ).toBeEnabled()

    const follows = (earlier: Element, later: Element) =>
      Boolean(
        earlier.compareDocumentPosition(later) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      )
    const notice = () => screen.getByText(/By signing up, you agree to the/)
    expect(
      follows(
        screen.getByRole("button", { name: "Sign up with email" }),
        notice(),
      ),
    ).toBe(true)

    // One notice for the card: opening the form moves it under the button.
    await user.click(screen.getByRole("button", { name: "Sign up with email" }))
    expect(screen.getAllByText(/you agree to the/)).toHaveLength(1)
    expect(
      follows(screen.getByRole("button", { name: "Create account" }), notice()),
    ).toBe(true)
  })

  it("carries a checked IP consent box into the provider round trip", async () => {
    const assign = stubNavigation()
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        authorization_url: "https://accounts.google.com/o/oauth2/auth?x=1",
        state: "the-state",
      }),
    )
    const user = userEvent.setup()
    renderPage("/signup", { ...open, ipConsentProviders: ["openai"] })

    await user.click(screen.getByRole("checkbox", { name: /OpenAI models/ }))
    await user.click(
      screen.getByRole("button", { name: "Sign up with Google" }),
    )

    await vi.waitFor(() => expect(assign).toHaveBeenCalled())
    expect(window.sessionStorage.getItem("otari.oauth.ip-consent")).toBe("true")
  })

  it("carries the accepted terms into the provider round trip", async () => {
    const assign = stubNavigation()
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        authorization_url: "https://accounts.google.com/o/oauth2/auth?x=1",
        state: "the-state",
      }),
    )
    const user = userEvent.setup()
    renderPage("/signup", {
      ...open,
      termsUrl: "https://otari.example.com/terms",
    })

    await user.click(
      screen.getByRole("button", { name: "Sign up with Google" }),
    )

    await vi.waitFor(() => expect(assign).toHaveBeenCalled())
    expect(window.sessionStorage.getItem("otari.oauth.state")).toBe("the-state")
    expect(window.sessionStorage.getItem("otari.oauth.terms-accepted")).toBe(
      "true",
    )
  })

  it("claims no acceptance on a deployment that published no terms", async () => {
    const assign = stubNavigation()
    window.sessionStorage.setItem("otari.oauth.terms-accepted", "true")
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        authorization_url: "https://accounts.google.com/o/oauth2/auth?x=1",
        state: "the-state",
      }),
    )
    const user = userEvent.setup()
    renderPage("/signup", open)

    await user.click(
      screen.getByRole("button", { name: "Sign up with Google" }),
    )

    await vi.waitFor(() => expect(assign).toHaveBeenCalled())
    // A stale acceptance from an earlier flow does not ride along.
    expect(
      window.sessionStorage.getItem("otari.oauth.terms-accepted"),
    ).toBeNull()
  })

  it("says so, and stays, when the gateway cannot start the sign-up", async () => {
    const assign = stubNavigation()
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Google sign-in is not configured." }, 503),
    )
    const user = userEvent.setup()
    renderPage("/signup", open)

    await user.click(
      screen.getByRole("button", { name: "Sign up with Google" }),
    )

    expect(await screen.findByRole("alert")).toBeInTheDocument()
    expect(assign).not.toHaveBeenCalled()
    expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.SIGNUP_FAILED, {
      authentication_method: "google",
      status: 503,
    })
    expect(
      screen.getByRole("button", { name: "Sign up with Google" }),
    ).toBeEnabled()
  })
})

describe("the password reveal", () => {
  it("shows what was typed on request, and hides it again", async () => {
    const user = userEvent.setup()
    renderPage()
    const field = screen.getByLabelText("Password")
    await user.type(field, "correct-horse")
    expect(field).toHaveAttribute("type", "password")

    // Guards, not checks: jsdom computes no cascade. The toggle is 32px at
    // every width, exempt from the phone-width 44px floor that would otherwise
    // widen the button and push its 44px bleed into the label above; the
    // measured result is a 32px box with a 6px bleed on every side.
    const toggle = screen.getByRole("button", { name: "Show password" })
    expect(toggle).toHaveClass("min-h-8!", "min-w-8!", "before:-inset-[7px]")

    await user.click(toggle)
    expect(field).toHaveAttribute("type", "text")
    expect(field).toHaveValue("correct-horse")

    await user.click(screen.getByRole("button", { name: "Hide password" }))
    expect(field).toHaveAttribute("type", "password")
  })
})

describe("SignupPage, reached from an app approval", () => {
  const APPROVAL =
    "/oauth/authorize?client_id=otari-cli&redirect_uri=http%3A%2F%2F127.0.0.1%2Fcallback&response_type=code&state=abc123"
  const signUpFor = (returnTo: string) =>
    `/signup?returnTo=${encodeURIComponent(returnTo)}`

  // The page asks the public app endpoint for the name the consent screen will
  // show, and posts the form to a different one, so the stand-in answers by
  // path rather than one response for everything.
  function answerNetwork(signupResponse: unknown = { message: "…" }) {
    vi.mocked(apiFetch).mockImplementation(async (path) => {
      if (String(path).startsWith("/oauth/apps/clients")) {
        return { name: "Otari CLI" } as never
      }
      return signupResponse as never
    })
  }

  beforeEach(() => {
    window.localStorage.clear()
  })

  it("says which app the account is for", async () => {
    answerNetwork()
    renderPage(signUpFor(APPROVAL), { openSignup: true })

    expect(
      await screen.findByText("Create an account to approve Otari CLI."),
    ).toBeInTheDocument()
  })

  it("keeps the approval for the tab the mailed link opens", () => {
    answerNetwork()
    renderPage(signUpFor(APPROVAL), { openSignup: true })

    expect(readReturnTo()).toBe(APPROVAL)
  })

  it("sends 'Sign in instead' back to the approval", () => {
    answerNetwork()
    renderPage(signUpFor(APPROVAL), { openSignup: true })

    expect(
      screen.getByRole("link", { name: "Sign in instead" }),
    ).toHaveAttribute("href", APPROVAL)
  })

  it("lands an invited address on the approval, and forgets the copy kept for the mail", async () => {
    answerNetwork({ message: "…", verified: true })
    const session = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response("{}", { status: 200 }))
    const user = userEvent.setup()
    renderPage(`${signUpFor(APPROVAL)}&email=ada%40example.com&invite=tok`)

    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Claim account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe(APPROVAL)
    })
    expect(readReturnTo()).toBe("")
    session.mockRestore()
  })

  it("leaves the home page alone when the sign-up names nothing", () => {
    answerNetwork()
    renderPage("/signup", { openSignup: true })

    expect(
      screen.getByRole("link", { name: "Sign in instead" }),
    ).toHaveAttribute("href", "/")
    expect(readReturnTo()).toBe("")
  })
})
