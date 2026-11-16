import { act } from "@testing-library/react"
import { vi } from "vitest"

import type {
  TurnstileApi,
  TurnstileRenderOptions,
} from "@/features/auth/turnstile"

/**
 * A stand-in for Cloudflare's `window.turnstile`, installed before a page
 * renders so the loader finds it and adds no script.
 *
 * `solve` plays the widget handing over a token, through the callback of the
 * widget rendered last. `uninstall` belongs in `afterEach`, since the global
 * outlives the test otherwise.
 */
export function installTurnstile() {
  const rendered: TurnstileRenderOptions[] = []
  const api: TurnstileApi = {
    render: vi.fn(
      (_container: HTMLElement, options: TurnstileRenderOptions) => {
        rendered.push(options)
        return `widget-${rendered.length}`
      },
    ),
    remove: vi.fn(),
  }
  Object.defineProperty(window, "turnstile", {
    configurable: true,
    value: api,
  })
  return {
    api,
    rendered,
    solve(token: string) {
      const latest = rendered.at(-1)
      if (!latest) {
        throw new Error("No Turnstile widget has been rendered")
      }
      act(() => latest.callback(token))
    },
  }
}

export function uninstallTurnstile() {
  Reflect.deleteProperty(window, "turnstile")
}
