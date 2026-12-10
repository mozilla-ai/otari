import { describe, expect, it } from "vitest"
import {
  expiryBoundError,
  expiryBoundHint,
  keyExpiryBound,
  keyExpirySentence,
  newKeyExpiryBound,
} from "@/features/keys/expiryLimit"
import { formatDateTimeMinutes } from "@/shared/helpers/format"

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
    expect(keyExpiryBound(30, key, NOW)).toEqual({
      kind: "limit",
      days: 30,
      latest: iso(20),
      createdAt: iso(-10),
    })
  })

  it("holds a key that expires past its limit at the expiry it has", () => {
    const key = { created_at: iso(-100), expires_at: iso(5) }
    expect(keyExpiryBound(30, key, NOW)).toEqual({
      kind: "held",
      days: 30,
      latest: iso(5),
    })
  })

  it("bounds a key with no expiry at the limit from now, however old it is", () => {
    for (const created of [iso(-10), iso(-100)]) {
      expect(
        keyExpiryBound(30, { created_at: created, expires_at: null }, NOW),
      ).toEqual({ kind: "never", days: 30, latest: iso(30) })
    }
  })

  it("bounds nothing where the deployment sets no limit", () => {
    expect(
      keyExpiryBound(0, { created_at: iso(-10), expires_at: iso(5) }, NOW),
    ).toEqual({ kind: "none" })
  })
})

describe("expiryBoundHint", () => {
  it("says the latest expiry and the limit behind it", () => {
    expect(expiryBoundHint(newKeyExpiryBound(30, NOW))).toMatch(
      /^Required, and no later than .+: this deployment lets a key live at most 30 days\.$/,
    )
    expect(
      expiryBoundHint(
        keyExpiryBound(30, { created_at: iso(-10), expires_at: iso(5) }, NOW),
      ),
    ).toMatch(
      /^No later than .+: this deployment lets a key live at most 30 days from its creation on .+\.$/,
    )
    expect(
      expiryBoundHint(
        keyExpiryBound(30, { created_at: iso(-100), expires_at: iso(5) }, NOW),
      ),
    ).toMatch(/so its expiry can only move earlier\.$/)
  })

  it("says a key with no expiry may keep none, or the latest date it may be given", () => {
    expect(
      expiryBoundHint(
        keyExpiryBound(30, { created_at: iso(-100), expires_at: null }, NOW),
      ),
    ).toMatch(
      /^Blank keeps no expiry, or choose a date no later than .+: this deployment lets an expiry be at most 30 days away\.$/,
    )
  })

  it("says nothing where the deployment sets no limit", () => {
    expect(expiryBoundHint({ kind: "none" })).toBe("")
  })
})

describe("expiryBoundError", () => {
  const bound = keyExpiryBound(
    30,
    { created_at: iso(-10), expires_at: iso(5) },
    NOW,
  )

  it("passes an expiry up to the limit, and the stored one sent back", () => {
    expect(expiryBoundError(bound, iso(20), iso(5))).toBe("")
    expect(expiryBoundError(bound, iso(1), iso(5))).toBe("")
    const held = keyExpiryBound(
      30,
      { created_at: iso(-100), expires_at: iso(5) },
      NOW,
    )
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

  it("lets a key with no expiry keep none, or take one up to the limit from now", () => {
    const never = keyExpiryBound(
      30,
      { created_at: iso(-100), expires_at: null },
      NOW,
    )
    expect(expiryBoundError(never, null, null)).toBe("")
    expect(expiryBoundError(never, iso(30), null)).toBe("")
    expect(expiryBoundError(never, iso(31), null)).toMatch(
      /^Pick a time no later than /,
    )
  })

  it("passes anything where the deployment sets no limit", () => {
    expect(expiryBoundError({ kind: "none" }, null, iso(5))).toBe("")
  })
})

describe("keyExpirySentence", () => {
  it("says when a key expires, and the limit on a new key", () => {
    expect(keyExpirySentence(iso(30), 30)).toBe(
      `It expires on ${formatDateTimeMinutes(iso(30))}. This deployment lets a new key live at most 30 days.`,
    )
    expect(keyExpirySentence(iso(30), 0)).toBe(
      `It expires on ${formatDateTimeMinutes(iso(30))}.`,
    )
  })

  it("says the expiry a rotated key keeps, apart from the limit", () => {
    expect(keyExpirySentence(iso(7), 30)).toBe(
      `It expires on ${formatDateTimeMinutes(iso(7))}. This deployment lets a new key live at most 30 days.`,
    )
  })

  it("says nothing of a key that never expires", () => {
    expect(keyExpirySentence("", 30)).toBe("")
  })
})
