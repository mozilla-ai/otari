import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { StrictMode } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { SsoAuthorizeResponse, SsoSessionPublic } from "@/client"
import { useAuth } from "@/features/auth/AuthContext"
import { SsoCallbackPage } from "@/features/auth/SsoCallbackPage"
import { API_ROOT } from "@/shared/api/client"
import { currentRoute } from "@/shared/helpers/appLocation"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { bootstrap } from "@/tests/fixtures"
import { pageShow } from "@/tests/pageShow"
import { AppProviders } from "@/tests/providers"
import { recordEvent, resetTelemetrySpy } from "@/tests/telemetry"

vi.mock("@/shared/telemetry/overlayTelemetry", async () => {
  const { telemetrySpy } = await import("@/tests/telemetry")
  return { useTelemetry: vi.fn(() => telemetrySpy) }
})

const STATE_KEY = "otari.sso.state"
const SLUG_KEY = "otari.sso.slug"
const NAME_KEY = "otari.sso.name"
const TERMS_KEY = "otari.sso.terms-accepted"
const RETURN_KEY = "otari.sso.return-route"
const COMPANY_KEY = "otari.dashboard.rememberedCompany"

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function sessionBody(
  overrides: Partial<SsoSessionPublic> = {},
): SsoSessionPublic {
  return {
    active_organization_id: null,
    expires_at: "2026-09-01T00:00:00Z",
    password_removed: false,
    user_id: "11111111-1111-1111-1111-111111111111",
    ...overrides,
  }
}

/** The page in isolation, with a signed-in marker to assert against. */
function Harness({ route }: { route: string }) {
  const { isAuthenticated } = useAuth()
  return isAuthenticated ? (
    <div>SIGNED IN</div>
  ) : (
    <SsoCallbackPage route={route} />
  )
}

function renderCallback(route: string) {
  return render(
    <AppProviders>
      <DeploymentProvider value={bootstrap()}>
        <Harness route={route} />
      </DeploymentProvider>
    </AppProviders>,
  )
}

beforeEach(() => {
  resetTelemetrySpy()
  window.sessionStorage.clear()
  window.localStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
  window.sessionStorage.clear()
  window.localStorage.clear()
  window.history.replaceState(null, "", "/")
})

describe("SsoCallbackPage", () => {
  it("spends the code for a session when the state matches the one this tab stored, and remembers the company", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    window.sessionStorage.setItem(NAME_KEY, "Acme")
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(sessionBody()))

    renderCallback("/sign-in/sso/callback?code=the-code&state=the-state")

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()
    const [url, init] = fetchMock.mock.calls[0] ?? []
    expect(url).toBe(`${API_ROOT}/auth/sso/callback`)
    expect(JSON.parse(String(init?.body))).toEqual({
      code: "the-code",
      state: "the-state",
      terms_accepted: false,
    })
    expect(
      JSON.parse(window.localStorage.getItem(COMPANY_KEY) ?? "null"),
    ).toEqual({ name: "Acme", slug: "acme" })
    await waitFor(() =>
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_SUCCESS, {
        authentication_method: "sso",
      }),
    )
  })

  it("names the organization, not its slug, while the sign-in is in flight", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme-corp-7f3a")
    window.sessionStorage.setItem(NAME_KEY, "Acme Corp")
    vi.spyOn(globalThis, "fetch").mockReturnValue(
      new Promise<Response>(() => {}),
    )

    renderCallback("/sign-in/sso/callback?state=the-state&code=the-code")

    expect(
      await screen.findByText("Finishing your sign-in with Acme Corp"),
    ).toBeInTheDocument()
    expect(screen.queryByText(/acme-corp-7f3a/)).not.toBeInTheDocument()
  })

  it("remembers nothing when the round trip carried no name", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(sessionBody()))

    renderCallback("/sign-in/sso/callback?code=the-code&state=the-state")

    expect(await screen.findByText("SIGNED IN")).toBeInTheDocument()
    expect(window.localStorage.getItem(COMPANY_KEY)).toBeNull()
  })

  it("forwards the iss the redirect carried, and substitutes none of its own", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(sessionBody()))

    renderCallback(
      "/sign-in/sso/callback?code=the-code&state=the-state&iss=https://idp.acme.example",
    )

    await screen.findByText("SIGNED IN")
    const [, init] = fetchMock.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toMatchObject({
      iss: "https://idp.acme.example",
    })
  })

  it("sends no iss when the redirect carried none", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(sessionBody()))

    renderCallback("/sign-in/sso/callback?code=the-code&state=the-state")

    await screen.findByText("SIGNED IN")
    const [, init] = fetchMock.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).not.toHaveProperty("iss")
  })

  it("does not remember the company when the sign-in fails", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Not registered here." }, 401),
    )

    renderCallback("/sign-in/sso/callback?code=the-code&state=the-state")

    await screen.findByRole("heading", {
      name: "That sign-in did not complete",
    })
    expect(window.localStorage.getItem(COMPANY_KEY)).toBeNull()
  })

  it("refuses a state that does not match, without spending the code", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    const fetchMock = vi.spyOn(globalThis, "fetch")

    renderCallback("/sign-in/sso/callback?code=the-code&state=somebody-elses")

    expect(
      await screen.findByRole("heading", {
        name: "That sign-in did not complete",
      }),
    ).toBeInTheDocument()
    expect(fetchMock).not.toHaveBeenCalled()
    await waitFor(() =>
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_FAILED, {
        authentication_method: "sso",
        error_code: "invalid_state",
      }),
    )
  })

  it("refuses a callback carrying a state but no code", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    const fetchMock = vi.spyOn(globalThis, "fetch")

    renderCallback("/sign-in/sso/callback?state=the-state")

    expect(
      await screen.findByText(
        /sent this browser back without an authorization code/,
      ),
    ).toBeInTheDocument()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("says so when the provider reports the person declined, and calls nothing", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    const fetchMock = vi.spyOn(globalThis, "fetch")

    renderCallback("/sign-in/sso/callback?error=access_denied&state=the-state")

    expect(await screen.findByText(/You may have declined/)).toBeInTheDocument()
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it("sends a tab that is already signed in to the dashboard rather than refusing a spent state", async () => {
    window.localStorage.setItem("otari.dashboard.hasSession", "1")
    const fetchMock = vi.spyOn(globalThis, "fetch")

    render(
      <AppProviders>
        <DeploymentProvider value={bootstrap()}>
          <SsoCallbackPage route="/sign-in/sso/callback?code=the-code&state=spent" />
        </DeploymentProvider>
      </AppProviders>,
    )

    await waitFor(() => expect(currentRoute()).toBe("/"))
    expect(fetchMock).not.toHaveBeenCalled()
    expect(recordEvent).not.toHaveBeenCalled()
  })

  it("returns to the page the sign-in started from", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    window.sessionStorage.setItem(RETURN_KEY, "/organization/billing")
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(sessionBody()))

    renderCallback("/sign-in/sso/callback?code=the-code&state=the-state")

    await screen.findByText("SIGNED IN")
    expect(currentRoute()).toBe("/organization/billing")
  })

  it("tells the person when the sign-in removed their earlier password", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse(sessionBody({ password_removed: true })),
    )

    render(
      <AppProviders>
        <DeploymentProvider value={bootstrap()}>
          <SsoCallbackPage route="/sign-in/sso/callback?code=the-code&state=the-state" />
        </DeploymentProvider>
      </AppProviders>,
    )

    expect(
      await screen.findByRole("heading", { name: "You're signed in" }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        /the password set on this account before then was removed/,
      ),
    ).toBeInTheDocument()
    // No link to the account page: the connection is this account's way in now,
    // so the password form there would refuse it.
    expect(
      screen.queryByRole("link", { name: "Set a new password" }),
    ).toBeNull()
    expect(
      screen.getByText(/That connection is how you sign in to this account/),
    ).toBeInTheDocument()
  })

  describe("on a deployment that publishes terms", () => {
    const realLocation = window.location
    const TERMS_URL = "https://otari.example.com/terms"

    function renderWithTerms(route: string) {
      return render(
        <AppProviders>
          <DeploymentProvider value={bootstrap({ terms_url: TERMS_URL })}>
            <Harness route={route} />
          </DeploymentProvider>
        </AppProviders>,
      )
    }

    afterEach(() => {
      Object.defineProperty(window, "location", {
        configurable: true,
        value: realLocation,
      })
    })

    it("asks for the terms a new account needs, and retries through the same connection", async () => {
      window.sessionStorage.setItem(STATE_KEY, "the-state")
      window.sessionStorage.setItem(SLUG_KEY, "acme")
      window.sessionStorage.setItem(RETURN_KEY, "/organization/billing")
      const assign = vi.fn()
      Object.defineProperty(window, "location", {
        configurable: true,
        value: { ...realLocation, assign },
      })
      const authorized: SsoAuthorizeResponse = {
        authorization_url: "https://idp.acme.example/authorize?x=1",
        state: "the-next-state",
      }
      const fetchMock = vi
        .spyOn(globalThis, "fetch")
        .mockResolvedValueOnce(
          jsonResponse(
            {
              detail: "Accept the terms of service to continue",
              code: "terms_not_accepted",
            },
            400,
          ),
        )
        .mockResolvedValueOnce(jsonResponse(authorized))
      const user = userEvent.setup()

      renderWithTerms("/sign-in/sso/callback?code=the-code&state=the-state")

      expect(
        await screen.findByRole("heading", {
          name: "Accept the terms to continue",
        }),
      ).toBeInTheDocument()
      const again = screen.getByRole("button", {
        name: "Continue signing in",
      })
      expect(screen.queryByRole("checkbox")).toBeNull()
      await user.click(again)

      await waitFor(() =>
        expect(assign).toHaveBeenCalledWith(
          "https://idp.acme.example/authorize?x=1",
        ),
      )
      expect(String(fetchMock.mock.calls[1]?.[0])).toBe(
        `${API_ROOT}/auth/sso/acme/authorize`,
      )
      expect(window.sessionStorage.getItem(STATE_KEY)).toBe("the-next-state")
      expect(window.sessionStorage.getItem(TERMS_KEY)).toBe("true")
      expect(window.sessionStorage.getItem(RETURN_KEY)).toBe(
        "/organization/billing",
      )
    })

    it("frees the retry when Back restores the page from the provider", async () => {
      window.sessionStorage.setItem(STATE_KEY, "the-state")
      window.sessionStorage.setItem(SLUG_KEY, "acme")
      const assign = vi.fn()
      Object.defineProperty(window, "location", {
        configurable: true,
        value: { ...realLocation, assign },
      })
      vi.spyOn(globalThis, "fetch")
        .mockResolvedValueOnce(
          jsonResponse(
            {
              detail: "Accept the terms of service to continue",
              code: "terms_not_accepted",
            },
            400,
          ),
        )
        .mockResolvedValueOnce(
          jsonResponse({
            authorization_url: "https://idp.acme.example/authorize?x=1",
            state: "the-next-state",
          }),
        )
      const user = userEvent.setup()
      renderWithTerms("/sign-in/sso/callback?code=the-code&state=the-state")
      const again = await screen.findByRole("button", {
        name: "Continue signing in",
      })
      await user.click(again)
      await waitFor(() => expect(assign).toHaveBeenCalled())

      pageShow(false)
      expect(again).toBeDisabled()
      pageShow(true)
      expect(again).toBeEnabled()
      expect(again).toHaveTextContent("Continue signing in")
    })

    it("keeps the company name across the retry, so it is not remembered by its slug", async () => {
      window.sessionStorage.setItem(STATE_KEY, "the-state")
      window.sessionStorage.setItem(SLUG_KEY, "acme")
      window.sessionStorage.setItem(NAME_KEY, "Acme")
      const assign = vi.fn()
      Object.defineProperty(window, "location", {
        configurable: true,
        value: { ...realLocation, assign },
      })
      vi.spyOn(globalThis, "fetch")
        .mockResolvedValueOnce(
          jsonResponse(
            {
              detail: "Accept the terms of service to continue",
              code: "terms_not_accepted",
            },
            400,
          ),
        )
        .mockResolvedValueOnce(
          jsonResponse({
            authorization_url: "https://idp.acme.example/authorize?x=1",
            state: "the-next-state",
          } satisfies SsoAuthorizeResponse),
        )
      const user = userEvent.setup()

      renderWithTerms("/sign-in/sso/callback?code=the-code&state=the-state")

      await screen.findByRole("heading", {
        name: "Accept the terms to continue",
      })
      await user.click(
        screen.getByRole("button", { name: "Continue signing in" }),
      )

      await waitFor(() =>
        expect(assign).toHaveBeenCalledWith(
          "https://idp.acme.example/authorize?x=1",
        ),
      )
      expect(window.sessionStorage.getItem(NAME_KEY)).toBe("Acme")
    })
  })

  it("spends the code once under StrictMode, which mounts every effect twice", async () => {
    window.sessionStorage.setItem(STATE_KEY, "the-state")
    window.sessionStorage.setItem(SLUG_KEY, "acme")
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(sessionBody()))

    render(
      <StrictMode>
        <AppProviders>
          <DeploymentProvider value={bootstrap()}>
            <Harness route="/sign-in/sso/callback?code=the-code&state=the-state" />
          </DeploymentProvider>
        </AppProviders>
      </StrictMode>,
    )

    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1))
    await waitFor(() =>
      expect(recordEvent).toHaveBeenCalledWith(TELEMETRY_EVENTS.LOGIN_SUCCESS, {
        authentication_method: "sso",
      }),
    )
    expect(recordEvent).not.toHaveBeenCalledWith(
      TELEMETRY_EVENTS.LOGIN_FAILED,
      expect.objectContaining({ error_code: "invalid_state" }),
    )
  })
})
