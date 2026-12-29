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
  afterEach(() => {
    vi.runAllTimers()
    vi.useRealTimers()
    vi.restoreAllMocks()
    window.history.replaceState(null, "", "/")
  })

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

  it("outlines a toggle by the name only its control carries", () => {
    revealSetting(
      page('<button aria-label="Freeze sign-ins">On</button>'),
      "Freeze sign-ins",
    )
    vi.advanceTimersByTime(1)
    expect(found()).toBe("On")
  })

  it("outlines a row whose name is a paragraph", () => {
    revealSetting(page("<p>Check on a schedule</p>"), "Check on a schedule")
    vi.advanceTimersByTime(1)
    expect(found()).toBe("Check on a schedule")
  })

  it("stops waiting after five seconds", async () => {
    const main = page("")
    revealSetting(main, "Schedule")
    vi.advanceTimersByTime(5_001)
    main.innerHTML = "<h2>Schedule</h2>"
    await Promise.resolve()
    expect(found()).toBeUndefined()
  })

  it("keeps the setting in view while the page grows around it", async () => {
    const main = page("<h2>Ceilings</h2>")
    const scroll = vi.fn()
    ;(main.querySelector("h2") as HTMLElement).scrollIntoView = scroll
    revealSetting(main, "Ceilings")
    vi.advanceTimersByTime(1)
    expect(scroll).toHaveBeenCalledTimes(1)
    main.prepend(document.createElement("div"))
    await Promise.resolve()
    expect(scroll).toHaveBeenCalledTimes(2)
  })

  it("does not outline a namesake on the next page", async () => {
    const main = page("")
    revealSetting(main, "Display name")
    vi.advanceTimersByTime(1)
    window.history.replaceState(null, "", "/elsewhere")
    main.innerHTML = "<label>Display name</label>"
    await Promise.resolve()
    expect(found()).toBeUndefined()
  })

  it("gives a setting asked for twice its whole time again", () => {
    const main = page("<h2>Schedule</h2>")
    revealSetting(main, "Schedule")
    vi.advanceTimersByTime(1_500)
    revealSetting(main, "Schedule")
    vi.advanceTimersByTime(1_500)
    expect(found()).toBe("Schedule")
    vi.advanceTimersByTime(600)
    expect(found()).toBeUndefined()
  })
})
