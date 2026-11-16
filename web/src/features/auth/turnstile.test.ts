import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { uninstallTurnstile } from "@/tests/turnstile"

const SCRIPT = 'script[src^="https://challenges.cloudflare.com/turnstile/"]'

// The loader remembers its script across calls, so each test takes a fresh copy.
async function freshLoader() {
  vi.resetModules()
  return import("@/features/auth/turnstile")
}

beforeEach(() => {
  uninstallTurnstile()
  for (const script of document.querySelectorAll(SCRIPT)) {
    script.remove()
  }
})

afterEach(() => {
  uninstallTurnstile()
})

describe("loadTurnstile", () => {
  it("adds Cloudflare's explicit-render script once, however many widgets ask", async () => {
    const { loadTurnstile, TURNSTILE_SCRIPT_URL } = await freshLoader()

    const first = loadTurnstile()
    const second = loadTurnstile()

    const scripts = document.querySelectorAll<HTMLScriptElement>(SCRIPT)
    expect(scripts).toHaveLength(1)
    expect(scripts[0]?.src).toBe(TURNSTILE_SCRIPT_URL)
    expect(TURNSTILE_SCRIPT_URL).toContain("render=explicit")

    const api = { render: vi.fn(), remove: vi.fn() }
    Object.defineProperty(window, "turnstile", {
      configurable: true,
      value: api,
    })
    scripts[0]?.dispatchEvent(new Event("load"))

    await expect(first).resolves.toBe(api)
    await expect(second).resolves.toBe(api)
  })

  it("forgets a script that failed, so the next page can try again", async () => {
    const { loadTurnstile, TURNSTILE_LOAD_FAILED } = await freshLoader()

    const failed = loadTurnstile()
    document.querySelector(SCRIPT)?.dispatchEvent(new Event("error"))

    await expect(failed).rejects.toThrow(TURNSTILE_LOAD_FAILED)
    expect(document.querySelector(SCRIPT)).toBeNull()

    void loadTurnstile().catch(() => undefined)
    expect(document.querySelectorAll(SCRIPT)).toHaveLength(1)
  })

  it("adds no script where the page already has Turnstile", async () => {
    const { loadTurnstile } = await freshLoader()
    const api = { render: vi.fn(), remove: vi.fn() }
    Object.defineProperty(window, "turnstile", {
      configurable: true,
      value: api,
    })

    await expect(loadTurnstile()).resolves.toBe(api)
    expect(document.querySelector(SCRIPT)).toBeNull()
  })
})
