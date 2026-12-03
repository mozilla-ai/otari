import { describe, expect, it } from "vitest"
import { expiryWasCapped } from "@/features/keys/expiryCap"

const SENT = "2027-06-01T12:00:00.000Z"
const CAP = "2027-03-01T12:00:00.000000+00:00"

describe("expiryWasCapped", () => {
  it("is true when the stored expiry ends sooner than the one sent", () => {
    expect(expiryWasCapped(SENT, CAP)).toBe(true)
  })

  it("is true when a key sent with no expiry comes back with one", () => {
    expect(expiryWasCapped(null, CAP)).toBe(true)
  })

  it("is false when the expiry is stored as sent, in another notation", () => {
    expect(expiryWasCapped(SENT, "2027-06-01T12:00:00+00:00")).toBe(false)
  })

  it("is false when a key sent with no expiry is stored with none", () => {
    expect(expiryWasCapped(null, null)).toBe(false)
  })
})
