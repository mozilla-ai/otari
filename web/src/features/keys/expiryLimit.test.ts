import { describe, expect, it } from "vitest"
import {
  expiryBoundError,
  expiryBoundHint,
  keyExpiryBound,
  keyExpirySentence,
  newKeyExpiryBound,
} from "@/features/keys/expiryLimit"

const DAY = 86_400_000
const NOW = Date.parse("2026-12-09T12:00:00.000Z")
const iso = (days: number) => new Date(NOW + days * DAY).toISOString()

describe("newKeyExpiryBound", () => {
  it("bounds a new key at the limit from now", () => {
    expect(newKeyExpiryBound(30, NOW)).toEqual({
      kind: "limit",
      days: 30,
      latest: iso(30),
      createdAt: "",
    })
  })

  it("leaves a new key free where the deployment sets no limit", () => {
    expect(newKeyExpiryBound(0, NOW)).toEqual({ kind: "none" })
  })
})

describe("keyExpiryBound", () => {
  it("bounds a key at its creation plus the limit", () => {
    const key = { created_at: iso(-10), expires_at: iso(5) }
    expect(keyExpiryBound(30, key)).toEqual({
      kind: "limit",
      days: 30,
      latest: iso(20),
      createdAt: iso(-10),
    })
  })

  it("holds a key that expires past its limit at the expiry it has", () => {
    const key = { created_at: iso(-100), expires_at: iso(5) }
    expect(keyExpiryBound(30, key)).toEqual({
      kind: "held",
      days: 30,
      latest: iso(5),
    })
  })

  it("leaves a key with no expiry free to be given one", () => {
    const key = { created_at: iso(-10), expires_at: null }
    expect(keyExpiryBound(30, key)).toEqual({
      kind: "never",
      days: 30,
      limit: iso(20),
    })
  })

  it("bounds nothing where the deployment sets no limit", () => {
    expect(
      keyExpiryBound(0, { created_at: iso(-10), expires_at: iso(5) }),
    ).toEqual({ kind: "none" })
  })
})

describe("expiryBoundHint", () => {
  it("says the latest expiry and the limit behind it", () => {
    expect(expiryBoundHint(newKeyExpiryBound(30, NOW), NOW)).toMatch(
      /^Required, and no later than .+: this deployment lets a key live at most 30 days\.$/,
    )
    expect(
      expiryBoundHint(
        keyExpiryBound(30, { created_at: iso(-10), expires_at: iso(5) }),
        NOW,
      ),
    ).toMatch(
      /^No later than .+: this deployment lets a key live at most 30 days from its creation on .+\.$/,
    )
    expect(
      expiryBoundHint(
        keyExpiryBound(30, { created_at: iso(-100), expires_at: iso(5) }),
        NOW,
      ),
    ).toMatch(/so its expiry can only move earlier\.$/)
  })

  it("says how a key with no expiry may be given one", () => {
    expect(
      expiryBoundHint(
        keyExpiryBound(30, { created_at: iso(-10), expires_at: null }),
        NOW,
      ),
    ).toMatch(
      /^Blank keeps no expiry\. A date set here can then move only earlier, or up to .+: this deployment lets a key live at most 30 days from its creation\.$/,
    )
    expect(
      expiryBoundHint(
        keyExpiryBound(30, { created_at: iso(-100), expires_at: null }),
        NOW,
      ),
    ).toBe(
      "Blank keeps no expiry. A date set here can then only move earlier: this key is older than this deployment’s 30-day limit.",
    )
  })

  it("says nothing where the deployment sets no limit", () => {
    expect(expiryBoundHint({ kind: "none" }, NOW)).toBe("")
  })
})

describe("expiryBoundError", () => {
  const bound = keyExpiryBound(30, { created_at: iso(-10), expires_at: iso(5) })

  it("passes an expiry up to the limit, and the stored one sent back", () => {
    expect(expiryBoundError(bound, iso(20), iso(5))).toBe("")
    expect(expiryBoundError(bound, iso(1), iso(5))).toBe("")
    const held = keyExpiryBound(30, {
      created_at: iso(-100),
      expires_at: iso(5),
    })
    expect(expiryBoundError(held, iso(5), iso(5))).toBe("")
  })

  it("refuses an expiry past the limit, or none", () => {
    expect(expiryBoundError(bound, iso(21), iso(5))).toMatch(
      /^Pick a time no later than /,
    )
    expect(expiryBoundError(bound, null, iso(5))).toMatch(
      /^This key needs an expiry no later than /,
    )
    expect(expiryBoundError(newKeyExpiryBound(30, NOW), null)).toMatch(
      /^This key needs an expiry no later than /,
    )
  })

  it("passes anything where nothing bounds the expiry", () => {
    expect(expiryBoundError({ kind: "none" }, null, iso(5))).toBe("")
    const never = keyExpiryBound(30, { created_at: iso(-10), expires_at: null })
    expect(expiryBoundError(never, iso(3650), null)).toBe("")
  })
})

describe("keyExpirySentence", () => {
  it("says when a key expires, and the limit behind it", () => {
    expect(keyExpirySentence(iso(30), 30)).toMatch(
      /^It expires on .+, as this deployment lets a key live at most 30 days\.$/,
    )
    expect(keyExpirySentence(iso(30), 0)).toMatch(/^It expires on .+\.$/)
  })

  it("says nothing of a key that never expires", () => {
    expect(keyExpirySentence("", 30)).toBe("")
  })
})
