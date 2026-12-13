import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import {
  approvalInRoute,
  approvalSignInReason,
  approvalSignUpReason,
  useApprovalAppName,
} from "@/features/auth/appApproval"
import { apiFetch } from "@/shared/api/client"

vi.mock("@/shared/api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/shared/api/client")>()
  return { ...actual, apiFetch: vi.fn() }
})

const APPROVAL =
  "/oauth/authorize?client_id=otari-cli&redirect_uri=http%3A%2F%2F127.0.0.1%2Fcallback&response_type=code&state=abc123"

function wrapper({ children }: { children: ReactNode }) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>
}

beforeEach(() => {
  vi.clearAllMocks()
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe("approvalInRoute", () => {
  it("reads the client and callback an approval link names", () => {
    expect(approvalInRoute(APPROVAL)).toEqual({
      clientId: "otari-cli",
      redirectUri: "http://127.0.0.1/callback",
    })
  })

  it("is only the approval page, and only when it names both parameters", () => {
    expect(approvalInRoute("/signup?client_id=otari-cli")).toBeNull()
    expect(approvalInRoute("/oauth/authorize")).toBeNull()
    expect(approvalInRoute("/oauth/authorize?client_id=otari-cli")).toBeNull()
    expect(
      approvalInRoute("/oauth/authorize?redirect_uri=http%3A%2F%2F127.0.0.1"),
    ).toBeNull()
    expect(approvalInRoute("/oauth/authorize/other?client_id=c")).toBeNull()
  })
})

describe("the approval card's sentences", () => {
  it("names the app once the gateway has said which one it is", () => {
    expect(approvalSignInReason("Otari CLI")).toBe(
      "Sign in to approve Otari CLI.",
    )
    expect(approvalSignUpReason("Otari CLI")).toBe(
      "Create an account to approve Otari CLI.",
    )
  })

  it("still says what is happening before the name arrives, or without one", () => {
    expect(approvalSignInReason(null)).toBe("Sign in to approve this app.")
    expect(approvalSignUpReason(null)).toBe(
      "Create an account to approve this app.",
    )
  })
})

describe("useApprovalAppName", () => {
  it("asks the public endpoint the consent screen asks", async () => {
    vi.mocked(apiFetch).mockResolvedValue({ name: "Otari CLI" } as never)

    const { result } = renderHook(() => useApprovalAppName(APPROVAL), {
      wrapper,
    })

    await waitFor(() => expect(result.current).toBe("Otari CLI"))
    const [path] = vi.mocked(apiFetch).mock.calls[0] ?? []
    expect(path).toBe(
      "/oauth/apps/clients?client_id=otari-cli&redirect_uri=http%3A%2F%2F127.0.0.1%2Fcallback",
    )
  })

  it("asks nothing on a page that is not an approval", () => {
    const { result } = renderHook(() => useApprovalAppName("/"), { wrapper })

    expect(result.current).toBeNull()
    expect(apiFetch).not.toHaveBeenCalled()
  })

  it("leaves the caller's fallback in place where the gateway does not know the app", async () => {
    vi.mocked(apiFetch).mockRejectedValue(new Error("Not Found"))

    const { result } = renderHook(() => useApprovalAppName(APPROVAL), {
      wrapper,
    })

    await waitFor(() => expect(apiFetch).toHaveBeenCalled())
    expect(result.current).toBeNull()
  })
})
