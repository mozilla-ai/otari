import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { AuthProvider } from "@/features/auth/AuthContext"
import { resetAwsWafSdkForTest } from "@/features/auth/awsWaf"
import { SignupPage } from "@/features/auth/SignupPage"
import { readSignInAddress } from "@/features/auth/signInAddress"
import { ApiError, apiFetch } from "@/shared/api/client"
import { currentRoute } from "@/shared/helpers/appLocation"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { ThemeProvider } from "@/shared/hooks/useTheme"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { bootstrap } from "@/tests/fixtures"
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

// `PublicAuthPage` passes the whole route down, so the plain page is the one
// reached from the sign-in screen and a `?email=` one is the accept page's
// handoff (otari#835).
// The page reads `open_signup`, `terms_url` and `privacy_url` off the bootstrap, so every
// render goes through a DeploymentProvider. Closed signup and no published
// terms is the default, matching a deployment that configured neither.
function renderPage(
  route = "/signup",
  deployment: {
    openSignup?: boolean
    termsUrl?: string | null
    privacyUrl?: string | null
    oauthProviders?: string[]
    awsWafIntegrationUrl?: string | null
    awsWafCaptchaApiKey?: string | null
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
          aws_waf_integration_url: deployment.awsWafIntegrationUrl ?? null,
          aws_waf_captcha_api_key: deployment.awsWafCaptchaApiKey ?? null,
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
  resetAwsWafSdkForTest()
  document.head.querySelectorAll('script[src*="jsapi.js"]').forEach((node) => {
    node.remove()
  })
  delete window.AwsWafIntegration
  delete window.AwsWafCaptcha
  window.history.replaceState(null, "", "/")
  window.sessionStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
  resetAwsWafSdkForTest()
  document.head.querySelectorAll('script[src*="jsapi.js"]').forEach((node) => {
    node.remove()
  })
  delete window.AwsWafIntegration
  delete window.AwsWafCaptcha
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

  // otari-ai#2100: the same form, reading as registration where the deployment
  // takes an address nobody added.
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

  it("offers no terms checkbox on a deployment that published none", () => {
    renderPage()

    expect(screen.queryByRole("checkbox")).toBeNull()
  })

  it("links no privacy policy on a deployment that published only terms", () => {
    renderPage("/signup", { termsUrl: "https://otari.example.com/terms" })

    expect(
      screen.getByRole("checkbox", { name: "I accept the Terms of Service" }),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link", { name: "Privacy Policy" })).toBeNull()
  })

  it("requires the published terms, and records the acceptance", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup", { termsUrl: "https://otari.example.com/terms" })

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    const submit = screen.getByRole("button", { name: "Claim account" })
    expect(submit).toBeDisabled()

    expect(
      screen.getByRole("link", { name: "Terms of Service" }),
    ).toHaveAttribute("href", "https://otari.example.com/terms")
    await user.click(screen.getByRole("checkbox"))
    await user.click(submit)

    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toEqual({
      email: "ada@example.com",
      password: "correct-horse",
      terms_accepted: true,
    })
  })

  it("links the privacy policy beside the terms where both are published", async () => {
    const opened = vi.spyOn(window, "open").mockReturnValue(null)
    const user = userEvent.setup()
    renderPage("/signup", {
      termsUrl: "https://otari.example.com/terms",
      privacyUrl: "https://otari.example.com/privacy",
    })

    const checkbox = screen.getByRole("checkbox", {
      name: "I accept the Terms of Service and the Privacy Policy",
    })
    expect(
      screen.getByRole("link", { name: "Terms of Service" }),
    ).toHaveAttribute("href", "https://otari.example.com/terms")
    const privacy = screen.getByRole("link", { name: "Privacy Policy" })
    expect(privacy).toHaveAttribute("href", "https://otari.example.com/privacy")
    expect(privacy).toHaveAttribute("target", "_blank")

    await user.click(privacy)
    expect(checkbox).not.toBeChecked()
    opened.mockRestore()
  })

  it("opens the terms without ticking the box that links to them", async () => {
    // The link sits inside the checkbox's label, which react-aria makes
    // pressable: without the guard on the anchor, reading the terms accepted
    // them (otari-ai#2146).
    const opened = vi.spyOn(window, "open").mockReturnValue(null)
    const user = userEvent.setup()
    renderPage("/signup", { termsUrl: "https://otari.example.com/terms" })

    await user.click(screen.getByRole("link", { name: "Terms of Service" }))

    expect(screen.getByRole("checkbox")).not.toBeChecked()
    // The half of the sentence that stayed in the label still toggles it.
    await user.click(screen.getByText("I accept the"))
    expect(screen.getByRole("checkbox")).toBeChecked()
    opened.mockRestore()
  })

  it("shows a password problem in the field's own message line", async () => {
    // One line, not two: the message takes the description's place rather than
    // stacking under it, so the card is the same height whether or not the
    // field is speaking. A card that changes height moves the animated
    // background measured against it (otari-ai#2146).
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

  it("holds the providers behind the published terms, as it holds the form", async () => {
    // A provider sign-up creates the account just as the form does, so it
    // needs the same acceptance (the gateway refuses one without it).
    const fetchMock = vi.spyOn(globalThis, "fetch")
    const user = userEvent.setup()
    renderPage("/signup", {
      ...open,
      termsUrl: "https://otari.example.com/terms",
    })

    const google = screen.getByRole("button", { name: "Sign up with Google" })
    expect(google).toBeDisabled()
    expect(
      screen.getByRole("button", { name: "Sign up with GitHub" }),
    ).toBeDisabled()
    expect(
      screen.getByRole("link", { name: "Terms of Service" }),
    ).toHaveAttribute("href", "https://otari.example.com/terms")
    await user.click(google)
    expect(fetchMock).not.toHaveBeenCalled()

    const follows = (earlier: Element, later: Element) =>
      Boolean(
        earlier.compareDocumentPosition(later) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      )
    const checkbox = () => screen.getByRole("checkbox")
    expect(
      follows(
        screen.getByRole("button", { name: "Sign up with email" }),
        checkbox(),
      ),
    ).toBe(true)

    // One box for the card: opening the form shows no second one.
    await user.click(screen.getByRole("button", { name: "Sign up with email" }))
    expect(screen.getAllByRole("checkbox")).toHaveLength(1)
    expect(follows(screen.getByLabelText("Password"), checkbox())).toBe(true)
    expect(
      follows(
        checkbox(),
        screen.getByRole("button", { name: "Create account" }),
      ),
    ).toBe(true)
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
      screen.getByRole("checkbox", { name: "I accept the Terms of Service" }),
    )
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

describe("AWS WAF signup verification", () => {
  const wafDeployment = {
    openSignup: true,
    awsWafIntegrationUrl:
      "https://111111111111.edge.sdk.awswaf.com/111111111111/test/",
    awsWafCaptchaApiKey: "waf-api-key-123",
  }

  it("loads no script and sends no token header when bootstrap fields are null", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup", { openSignup: true })

    expect(document.head.querySelector('script[src*="jsapi.js"]')).toBeNull()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(init?.headers).toBeUndefined()
  })

  it("loads the SDK once, acquires a token, and sends it with signup", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const getToken = vi.fn().mockResolvedValue("waf-token-abc")
    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    const scripts = document.head.querySelectorAll('script[src*="jsapi.js"]')
    expect(scripts).toHaveLength(1)
    window.AwsWafIntegration = { getToken }
    scripts[0]?.dispatchEvent(new Event("load"))

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
    expect(getToken).toHaveBeenCalledTimes(1)
    expect(
      document.head.querySelectorAll('script[src*="jsapi.js"]'),
    ).toHaveLength(1)
    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(init?.headers).toEqual({ "x-aws-waf-token": "waf-token-abc" })
  })

  it("renders CAPTCHA on HTTP 405 and retries signup once after solving", async () => {
    vi.mocked(apiFetch)
      .mockRejectedValueOnce(new ApiError(405, "Method Not Allowed"))
      .mockResolvedValueOnce({ message: "…" } as never)

    let solveCaptcha!: (token: string) => void
    const renderCaptcha = vi.fn(
      (
        _el: HTMLElement,
        options: { apiKey: string; onSuccess: (token: string) => void },
      ) => {
        solveCaptcha = options.onSuccess
      },
    )
    window.AwsWafIntegration = {
      getToken: vi.fn().mockResolvedValue("initial-token"),
    }
    window.AwsWafCaptcha = { renderCaptcha }

    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      expect(renderCaptcha).toHaveBeenCalledTimes(1)
    })
    expect(renderCaptcha.mock.calls[0]?.[1]).toMatchObject({
      apiKey: "waf-api-key-123",
    })

    act(() => {
      solveCaptcha("solved-captcha-token")
    })

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
    expect(vi.mocked(apiFetch)).toHaveBeenCalledTimes(2)
    expect(vi.mocked(apiFetch).mock.calls[1]?.[1]?.headers).toEqual({
      "x-aws-waf-token": "solved-captcha-token",
    })
  })

  it("shows an error and stops looping when the post-CAPTCHA retry also returns 405", async () => {
    vi.mocked(apiFetch)
      .mockRejectedValueOnce(new ApiError(405, "Method Not Allowed"))
      .mockRejectedValueOnce(new ApiError(405, "Method Not Allowed"))

    let solveCaptcha!: (token: string) => void
    const renderCaptcha = vi.fn(
      (_el: HTMLElement, options: { onSuccess: (token: string) => void }) => {
        solveCaptcha = options.onSuccess
      },
    )
    window.AwsWafIntegration = {
      getToken: vi.fn().mockResolvedValue("initial-token"),
    }
    window.AwsWafCaptcha = { renderCaptcha }

    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      expect(renderCaptcha).toHaveBeenCalledTimes(1)
    })
    act(() => {
      solveCaptcha("solved-token")
    })

    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Google or GitHub/i,
    )
    expect(renderCaptcha).toHaveBeenCalledTimes(1)
    expect(vi.mocked(apiFetch)).toHaveBeenCalledTimes(2)
  })

  it("shows the block message on HTTP 403 with signup_verification_required", async () => {
    vi.mocked(apiFetch).mockRejectedValue(
      new ApiError(403, "Forbidden", "signup_verification_required"),
    )
    window.AwsWafIntegration = {
      getToken: vi.fn().mockResolvedValue("token-1"),
    }

    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent(/script blockers/i)
    expect(alert).toHaveTextContent(/Google or GitHub/i)
  })

  it("preserves backend HTTP 403 messages that include an application error code", async () => {
    vi.mocked(apiFetch).mockRejectedValue(
      new ApiError(403, "Sign-up is closed for this domain.", "domain_blocked"),
    )
    window.AwsWafIntegration = {
      getToken: vi.fn().mockResolvedValue("token-1"),
    }

    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent("Sign-up is closed for this domain.")
    expect(alert).not.toHaveTextContent(/script blockers/i)
  })

  it("shows the block message on managed WAF HTTP 403 with no error code", async () => {
    vi.mocked(apiFetch).mockRejectedValue(new ApiError(403, "Forbidden"))
    window.AwsWafIntegration = {
      getToken: vi.fn().mockResolvedValue("token-1"),
    }

    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    const alert = await screen.findByRole("alert")
    expect(alert).toHaveTextContent(/script blockers/i)
  })

  it("still sends signup when the WAF script fails to load", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    document.head
      .querySelector('script[src*="jsapi.js"]')
      ?.dispatchEvent(new Event("error"))

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      const retryScript = document.head.querySelector('script[src*="jsapi.js"]')
      expect(retryScript).not.toBeNull()
      retryScript?.dispatchEvent(new Event("error"))
    })

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(init?.headers).toBeUndefined()
  })

  it("aborts signup when unmounted while waiting for the WAF token", async () => {
    let resolveToken!: (token: string) => void
    window.AwsWafIntegration = {
      getToken: vi.fn(
        () =>
          new Promise<string>((resolve) => {
            resolveToken = resolve
          }),
      ),
    }

    const user = userEvent.setup()
    const rendered = renderPage("/signup", wafDeployment)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      expect(resolveToken).toBeDefined()
    })

    rendered.unmount()
    act(() => {
      resolveToken("late-token")
    })
    await Promise.resolve()

    expect(vi.mocked(apiFetch)).not.toHaveBeenCalled()
  })

  it("shows an error and keeps form values when CAPTCHA onError fires", async () => {
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(405, "Method Not Allowed"),
    )
    let failCaptcha!: (err: unknown) => void
    window.AwsWafIntegration = {
      getToken: vi.fn().mockResolvedValue("initial-token"),
    }
    window.AwsWafCaptcha = {
      renderCaptcha: vi.fn(
        (_el: HTMLElement, options: { onError: (err: unknown) => void }) => {
          failCaptcha = options.onError
        },
      ),
    }

    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    await user.click(screen.getByRole("button", { name: "Create account" }))

    await vi.waitFor(() => {
      expect(failCaptcha).toBeDefined()
    })
    act(() => {
      failCaptcha(new Error("captcha load failed"))
    })

    expect(await screen.findByRole("alert")).toHaveTextContent(
      /Google or GitHub/i,
    )
    expect(screen.getByLabelText("Email")).toHaveValue("ada@example.com")
    expect(screen.getByLabelText("Password")).toHaveValue("correct-horse")
  })

  it("loads the script only once across two fast submits", async () => {
    vi.mocked(apiFetch)
      .mockRejectedValueOnce(new ApiError(500, "Temporary failure"))
      .mockResolvedValueOnce({ message: "…" } as never)

    const user = userEvent.setup()
    renderPage("/signup", wafDeployment)

    const script = document.head.querySelector('script[src*="jsapi.js"]')
    window.AwsWafIntegration = {
      getToken: vi.fn().mockResolvedValue("token-fast"),
    }
    script?.dispatchEvent(new Event("load"))

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.type(screen.getByLabelText("Password"), "correct-horse")
    const button = screen.getByRole("button", { name: "Create account" })
    await user.click(button)
    await screen.findByRole("alert")
    await user.click(button)

    await vi.waitFor(() => {
      expect(currentRoute()).toBe("/check-email?type=signup")
    })
    expect(
      document.head.querySelectorAll('script[src*="jsapi.js"]'),
    ).toHaveLength(1)
  })
})
