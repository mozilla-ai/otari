import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { ResendVerificationPage } from "@/features/auth/ResendVerificationPage"
import {
  readSignInAddress,
  rememberSignInAddress,
} from "@/features/auth/signInAddress"
import { ApiError, apiFetch } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { ThemeProvider } from "@/shared/hooks/useTheme"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { bootstrap } from "@/tests/fixtures"
import { recordEvent, resetTelemetrySpy } from "@/tests/telemetry"
import { installTurnstile, uninstallTurnstile } from "@/tests/turnstile"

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

function renderPage(turnstileSiteKey: string | null = null) {
  const client = new QueryClient({
    defaultOptions: { mutations: { retry: false } },
  })
  return render(
    <QueryClientProvider client={client}>
      <DeploymentProvider
        value={bootstrap({ turnstile_site_key: turnstileSiteKey })}
      >
        <ThemeProvider>
          <ResendVerificationPage />
        </ThemeProvider>
      </DeploymentProvider>
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  vi.clearAllMocks()
  window.sessionStorage.clear()
  resetTelemetrySpy()
  window.location.hash = ""
})

afterEach(() => {
  vi.restoreAllMocks()
  uninstallTurnstile()
  window.location.hash = ""
})

vi.mock("@/features/auth/overlayPublicAuthFields", () => ({
  PublicAuthFields: ({ page, isBusy }: { page: string; isBusy: boolean }) => (
    <p>{`fields for ${page}, ${isBusy ? "busy" : "idle"}`}</p>
  ),
}))

describe("ResendVerificationPage", () => {
  it("renders the edition's own fields ahead of the address", () => {
    renderPage()

    expect(
      screen.getByText("fields for resend-verification, idle"),
    ).toBeInTheDocument()
  })

  it("sends a fresh link and lands on the check-email page", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.click(screen.getByRole("button", { name: "Send link" }))

    await vi.waitFor(() => {
      expect(window.location.hash).toBe("#/check-email?type=resend")
    })
    const [path, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(path).toBe("/auth/resend-verification")
    expect(JSON.parse(String(init?.body))).toEqual({
      email: "ada@example.com",
    })
    expect(
      document.querySelector('script[src*="challenges.cloudflare.com"]'),
    ).toBeNull()
  })

  it("starts from the address the page before handed over, and passes it on", async () => {
    rememberSignInAddress("ada@example.com")
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage()

    expect(screen.getByLabelText("Email")).toHaveValue("ada@example.com")
    await user.clear(screen.getByLabelText("Email"))
    await user.type(screen.getByLabelText("Email"), "grace@example.com")
    await user.click(screen.getByRole("button", { name: "Send link" }))

    await vi.waitFor(() => {
      expect(window.location.hash).toBe("#/check-email?type=resend")
    })
    expect(readSignInAddress()).toBe("grace@example.com")
  })
})

describe("the telemetry the resend page records", () => {
  it("records the link once the gateway has sent it", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.click(screen.getByRole("button", { name: "Send link" }))

    await vi.waitFor(() => {
      expect(recordEvent).toHaveBeenCalledWith(
        TELEMETRY_EVENTS.RESEND_VERIFICATION_CLICKED,
      )
    })
  })

  it("records nothing when the gateway refused to send one", async () => {
    // On the send rather than on the click: a request the gateway refused is
    // not a link anybody was sent.
    vi.mocked(apiFetch).mockRejectedValue(new Error("nope"))
    const user = userEvent.setup()
    renderPage()

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await user.click(screen.getByRole("button", { name: "Send link" }))

    await vi.waitFor(() => {
      expect(apiFetch).toHaveBeenCalled()
    })
    expect(recordEvent).not.toHaveBeenCalled()
  })
})

describe("the captcha on the resend page", () => {
  const SITE_KEY = "1x00000000000000000000AA"

  it("sends the widget's token once there is one", async () => {
    const turnstile = installTurnstile()
    vi.mocked(apiFetch).mockResolvedValue({ message: "…" } as never)
    const user = userEvent.setup()
    renderPage(SITE_KEY)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await vi.waitFor(() => {
      expect(turnstile.rendered).toHaveLength(1)
    })
    expect(turnstile.rendered[0]).toMatchObject({
      sitekey: SITE_KEY,
      action: "resend_verification",
    })
    expect(screen.getByRole("button", { name: "Send link" })).toBeDisabled()

    turnstile.solve("token-1")
    await user.click(screen.getByRole("button", { name: "Send link" }))

    await vi.waitFor(() => {
      expect(window.location.hash).toBe("#/check-email?type=resend")
    })
    const [, init] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toEqual({
      email: "ada@example.com",
      captcha_token: "token-1",
    })
  })

  it("renders a fresh widget after the gateway refuses the send", async () => {
    const turnstile = installTurnstile()
    vi.mocked(apiFetch).mockRejectedValue(
      new ApiError(
        503,
        "The captcha could not be checked right now. Try again in a moment",
        "captcha_unavailable",
      ),
    )
    const user = userEvent.setup()
    renderPage(SITE_KEY)

    await user.type(screen.getByLabelText("Email"), "ada@example.com")
    await vi.waitFor(() => {
      expect(turnstile.rendered).toHaveLength(1)
    })
    turnstile.solve("token-1")
    await user.click(screen.getByRole("button", { name: "Send link" }))

    expect(
      await screen.findByText(
        "The captcha could not be checked right now. Try again in a moment",
      ),
    ).toBeInTheDocument()
    expect(turnstile.api.remove).toHaveBeenCalledWith("widget-1")
    await vi.waitFor(() => {
      expect(turnstile.rendered).toHaveLength(2)
    })
    expect(screen.getByRole("button", { name: "Send link" })).toBeDisabled()
  })
})
