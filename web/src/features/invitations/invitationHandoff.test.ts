// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from "vitest"
import {
  forgetInvitationToken,
  readInvitationToken,
  rememberInvitationToken,
} from "./invitationHandoff"

describe("the invitation token kept across a sign-in", () => {
  beforeEach(() => {
    window.sessionStorage.clear()
  })

  it("answers empty when nothing was kept", () => {
    expect(readInvitationToken()).toBe("")
  })

  it("gives back what was kept, without clearing it", () => {
    rememberInvitationToken("tok-1")

    expect(readInvitationToken()).toBe("tok-1")
    // Two readers: the signup page proves the address with it, and the accept
    // page accepts with it once the session arrives.
    expect(readInvitationToken()).toBe("tok-1")
  })

  it("replaces an earlier token, so a second link cannot accept the first", () => {
    rememberInvitationToken("tok-1")
    rememberInvitationToken("tok-2")

    expect(readInvitationToken()).toBe("tok-2")
  })

  it("forgets on request", () => {
    rememberInvitationToken("tok-1")
    forgetInvitationToken()

    expect(readInvitationToken()).toBe("")
  })

  it("keeps nothing for an empty token, so a bad link clears a stale one", () => {
    rememberInvitationToken("tok-1")
    rememberInvitationToken("")

    expect(readInvitationToken()).toBe("")
  })

  it("survives storage being switched off", () => {
    const refuse = () => {
      throw new Error("storage is off")
    }
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(refuse)
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(refuse)
    vi.spyOn(Storage.prototype, "removeItem").mockImplementation(refuse)

    expect(() => rememberInvitationToken("tok-1")).not.toThrow()
    expect(readInvitationToken()).toBe("")
    expect(() => forgetInvitationToken()).not.toThrow()

    vi.restoreAllMocks()
  })
})
