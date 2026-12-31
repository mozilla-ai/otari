import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import type { ReactNode } from "react"
import { afterEach, expect, it, vi } from "vitest"

import { useMcpSignIn } from "@/features/tools/useMcpSignIn"
import { workspaceMcpScope } from "@/shared/api/mcpServerScope"

afterEach(() => {
  vi.restoreAllMocks()
})

it("closes the blank popup when the page goes before the sign-in starts", () => {
  // The start never answers, as when the person leaves while it is on its way.
  vi.spyOn(globalThis, "fetch").mockImplementation(
    () => new Promise<Response>(() => {}),
  )
  const popup = { closed: false, close: vi.fn() }
  const client = new QueryClient()
  const { result, unmount } = renderHook(
    () =>
      useMcpSignIn({
        scope: workspaceMcpScope("w-1"),
        returnTo: "/mcp-servers/s-1",
        openWindow: () => popup as unknown as Window,
      }),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={client}>{children}</QueryClientProvider>
      ),
    },
  )

  act(() => result.current.start("s-1", "connect"))
  expect(popup.close).not.toHaveBeenCalled()
  unmount()

  expect(popup.close).toHaveBeenCalledOnce()
})

it("is no longer busy when Back restores a page that left for the provider", async () => {
  vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
    Response.json({ authorization_url: "https://provider.test/authorize" }),
  )
  const onLeave = vi.fn()
  const client = new QueryClient()
  const { result } = renderHook(
    () =>
      useMcpSignIn({
        scope: workspaceMcpScope("w-1"),
        returnTo: "/mcp-servers/s-1",
        openWindow: () => undefined,
        onLeave,
      }),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={client}>{children}</QueryClientProvider>
      ),
    },
  )

  act(() => result.current.start("s-1", "connect"))
  await waitFor(() => expect(onLeave).toHaveBeenCalledOnce())
  expect(result.current.running).toBeDefined()

  const restored = new Event("pageshow")
  Object.defineProperty(restored, "persisted", { value: true })
  act(() => {
    window.dispatchEvent(restored)
  })

  expect(result.current.running).toBeUndefined()
})

it("stays busy when Back restores a page whose popup is still open", () => {
  vi.spyOn(globalThis, "fetch").mockReturnValue(new Promise(() => {}))
  const popup = { closed: false, close: vi.fn() } as unknown as Window
  const client = new QueryClient()
  const { result } = renderHook(
    () =>
      useMcpSignIn({
        scope: workspaceMcpScope("w-1"),
        returnTo: "/mcp-servers/s-1",
        openWindow: () => popup,
      }),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={client}>{children}</QueryClientProvider>
      ),
    },
  )

  act(() => result.current.start("s-1", "connect"))
  const restored = new Event("pageshow")
  Object.defineProperty(restored, "persisted", { value: true })
  act(() => {
    window.dispatchEvent(restored)
  })

  expect(result.current.running).toBeDefined()
})
