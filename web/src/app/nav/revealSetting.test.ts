// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { revealSetting } from "./revealSetting"

function page(html: string) {
  document.body.innerHTML = `<main>${html}</main>`
  return document.querySelector("main") as HTMLElement
}
const found = () => document.querySelector("[data-found]")?.textContent

describe("revealSetting", () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())

  it("outlines the setting for a moment, however the page dresses its name", () => {
    revealSetting(page("<h2>Rate limit rules (3)</h2>"), "Rate limit rules")
    vi.advanceTimersByTime(1)
    expect(found()).toBe("Rate limit rules (3)")
    vi.advanceTimersByTime(2_000)
    expect(found()).toBeUndefined()
  })

  it("waits for a setting the page is still loading", async () => {
    const main = page("")
    revealSetting(main, "Schedule")
    vi.advanceTimersByTime(1)
    main.innerHTML = "<h2>Schedule</h2>"
    await Promise.resolve()
    expect(found()).toBe("Schedule")
  })

  it("does not move a page the reader has started to scroll", async () => {
    const main = page("")
    revealSetting(main, "Schedule")
    vi.advanceTimersByTime(1)
    window.dispatchEvent(new Event("wheel"))
    main.innerHTML = "<h2>Schedule</h2>"
    await Promise.resolve()
    expect(found()).toBeUndefined()
  })
})
