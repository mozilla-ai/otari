// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest"

import {
  forgetReturnTo,
  RETURN_TO_LIFETIME_MS,
  readReturnTo,
  rememberReturnTo,
  returnToFromRoute,
} from "@/features/auth/signupReturn"

// The approval `otari setup` prints, as the sign-in screen hands it to sign-up.
const APPROVAL =
  "/oauth/authorize?client_id=otari-cli&redirect_uri=http%3A%2F%2F127.0.0.1%2Fcallback&response_type=code&state=abc123"

const signupRoute = (returnTo: string) =>
  `/signup?returnTo=${encodeURIComponent(returnTo)}`

beforeEach(() => {
  window.localStorage.clear()
})

describe("returnToFromRoute", () => {
  it("keeps an approval route, query string and all", () => {
    expect(returnToFromRoute(signupRoute(APPROVAL))).toBe(APPROVAL)
  })

  it("keeps another page the router serves", () => {
    expect(returnToFromRoute(signupRoute("/usage?range=7d"))).toBe(
      "/usage?range=7d",
    )
  })

  it("refuses a destination that would leave this origin", () => {
    for (const value of [
      "https://evil.example/x",
      "//evil.example/x",
      "/\\evil.example",
      "javascript:alert(1)",
    ]) {
      expect(returnToFromRoute(signupRoute(value))).toBeNull()
    }
  })

  it("names nothing on a sign-up route that carries none", () => {
    expect(returnToFromRoute("/signup")).toBeNull()
    expect(returnToFromRoute("/signup?email=ada%40example.com")).toBeNull()
    // Only the sign-up page reads the parameter, so another page carrying one
    // cannot smuggle a destination in through it.
    expect(
      returnToFromRoute(`/?returnTo=${encodeURIComponent(APPROVAL)}`),
    ).toBe(null)
  })
})

describe("rememberReturnTo", () => {
  it("keeps the page across the tab the mailed link opens", () => {
    rememberReturnTo(signupRoute(APPROVAL))

    expect(readReturnTo()).toBe(APPROVAL)
    expect(window.localStorage.length).toBe(1)
  })

  it("drops one past its lifetime, and forgets it", () => {
    const savedAt = Date.now()
    rememberReturnTo(signupRoute(APPROVAL), savedAt)

    expect(readReturnTo(savedAt + RETURN_TO_LIFETIME_MS - 1)).toBe(APPROVAL)
    expect(readReturnTo(savedAt + RETURN_TO_LIFETIME_MS + 1)).toBe("")
    // Not merely ignored: the entry is gone, so nothing can revive it.
    expect(window.localStorage.length).toBe(0)
  })

  it("keeps one for thirty minutes and drops it after", () => {
    // The requirement in minutes, not in terms of the constant: an entry the
    // visitor abandoned half an hour ago must not steer a later visit.
    const now = Date.now()
    rememberReturnTo(signupRoute(APPROVAL), now - 29 * 60 * 1000)
    expect(readReturnTo(now)).toBe(APPROVAL)

    rememberReturnTo(signupRoute(APPROVAL), now - 31 * 60 * 1000)
    expect(readReturnTo(now)).toBe("")
  })

  it("forgets an earlier sign-up's page when a later one names none", () => {
    rememberReturnTo(signupRoute(APPROVAL))
    rememberReturnTo("/signup")

    expect(readReturnTo()).toBe("")
  })

  it("stores nothing a later read would refuse", () => {
    rememberReturnTo(signupRoute("//evil.example/x"))

    expect(readReturnTo()).toBe("")
    expect(window.localStorage.length).toBe(0)
  })

  it("refuses a stored entry it did not write, and one it can no longer trust", () => {
    const key = "otari.dashboard.signupReturnTo"
    window.localStorage.setItem(key, "not json")
    expect(readReturnTo()).toBe("")

    window.localStorage.setItem(
      key,
      JSON.stringify({ path: "https://evil.example/x", savedAt: Date.now() }),
    )
    expect(readReturnTo()).toBe("")
  })

  it("forgets the page when asked", () => {
    rememberReturnTo(signupRoute(APPROVAL))
    forgetReturnTo()

    expect(readReturnTo()).toBe("")
  })
})
