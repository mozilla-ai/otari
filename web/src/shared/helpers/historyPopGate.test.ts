import { describe, expect, it, vi } from "vitest"

import {
  holdHistoryPops,
  installHistoryPopGate,
} from "@/shared/helpers/historyPopGate"

installHistoryPopGate(window)
// Added after the gate, as the router's listener is.
const later = vi.fn()
window.addEventListener("popstate", later)

function pop() {
  later.mockClear()
  window.dispatchEvent(new PopStateEvent("popstate"))
}

describe("historyPopGate", () => {
  it("keeps a pop a hold takes from every later listener", () => {
    const release = holdHistoryPops(() => true)
    pop()
    expect(later).not.toHaveBeenCalled()
    release()
  })

  it("passes a pop no hold takes, and stops asking a released hold", () => {
    const declines = vi.fn(() => false)
    const release = holdHistoryPops(declines)
    pop()
    expect(declines).toHaveBeenCalledTimes(1)
    expect(later).toHaveBeenCalledTimes(1)

    release()
    pop()
    expect(declines).toHaveBeenCalledTimes(1)
    expect(later).toHaveBeenCalledTimes(1)
  })

  it("installs once however often it is asked", () => {
    const add = vi.fn()
    installHistoryPopGate({ addEventListener: add })
    expect(add).not.toHaveBeenCalled()
  })
})
