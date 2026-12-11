import { renderHook } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { installHistoryPopGate } from "@/shared/helpers/historyPopGate"
import { useHistoryPopGuard } from "@/shared/hooks/useHistoryPopGuard"

const pathLeaves = (from: URL, to: URL) => from.pathname !== to.pathname

/**
 * Back, as the browser does it: the address moves, then `popstate` fires. The
 * listener that notices it is added before the guard's gate, so the guard
 * holding the pop does not hide it.
 */
async function browserBack() {
  const popped = new Promise((resolve) => {
    notice = resolve
  })
  window.history.back()
  await popped
}

let notice: (event: unknown) => void = () => {}
window.addEventListener("popstate", (event) => notice(event))
// Then the gate, ahead of everything else, as `main.tsx` installs it.
installHistoryPopGate(window)

let later: ReturnType<typeof vi.fn<(event: Event) => void>>

beforeEach(() => {
  window.history.replaceState(null, "", "/organization")
  window.history.pushState({ __TSR_index: 1 }, "", "/import?source=openrouter")
  // Whoever listens after the guard, as the router does.
  later = vi.fn<(event: Event) => void>()
  window.addEventListener("popstate", later)
})
afterEach(() => {
  window.removeEventListener("popstate", later)
})

describe("useHistoryPopGuard", () => {
  it("holds a pop that leaves, puts the page's entry back and asks", async () => {
    const onHeld = vi.fn()
    let isActive = true
    renderHook(() =>
      useHistoryPopGuard({
        isActive: () => isActive,
        isLeaving: pathLeaves,
        onHeld,
      }),
    )

    await browserBack()

    expect(onHeld).toHaveBeenCalledTimes(1)
    expect(later).not.toHaveBeenCalled()
    expect(`${window.location.pathname}${window.location.search}`).toBe(
      "/import?source=openrouter",
    )
    // The router's index rides along, so its later moves measure right.
    expect(window.history.state).toEqual({ __TSR_index: 1 })

    // Asked again on another Back, and the address stays.
    await browserBack()
    expect(onHeld).toHaveBeenCalledTimes(2)
    expect(window.location.pathname).toBe("/import")

    // Once the answer is to go, the entry the pop reached is one Back away.
    isActive = false
    await browserBack()
    expect(window.location.pathname).toBe("/organization")
  })

  it("lets a pop through while nothing is at stake", async () => {
    const onHeld = vi.fn()
    renderHook(() =>
      useHistoryPopGuard({
        isActive: () => false,
        isLeaving: pathLeaves,
        onHeld,
      }),
    )

    await browserBack()

    expect(onHeld).not.toHaveBeenCalled()
    expect(later).toHaveBeenCalledTimes(1)
    expect(window.location.pathname).toBe("/organization")
  })

  it("lets a pop through that stays on the page", async () => {
    window.history.replaceState(null, "", "/import?source=openrouter")
    window.history.pushState(null, "", "/import?source=openrouter#key")
    const onHeld = vi.fn()
    renderHook(() =>
      useHistoryPopGuard({
        isActive: () => true,
        isLeaving: pathLeaves,
        onHeld,
      }),
    )

    await browserBack()

    expect(onHeld).not.toHaveBeenCalled()
    expect(later).toHaveBeenCalledTimes(1)
  })

  it("stops holding once unmounted", async () => {
    const onHeld = vi.fn()
    const { unmount } = renderHook(() =>
      useHistoryPopGuard({
        isActive: () => true,
        isLeaving: pathLeaves,
        onHeld,
      }),
    )
    unmount()

    await browserBack()

    expect(onHeld).not.toHaveBeenCalled()
    expect(window.location.pathname).toBe("/organization")
  })
})
