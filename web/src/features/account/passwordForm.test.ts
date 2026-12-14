import { describe, expect, it } from "vitest"
import type { CallerIdentity } from "@/client"

import {
  canSetPassword,
  passwordAction,
  passwordDialogDescription,
  passwordFormShape,
  passwordSummary,
} from "./passwordForm"

function caller(overrides: Partial<CallerIdentity> = {}): CallerIdentity {
  return {
    user_id: "00000000-0000-0000-0000-000000000001",
    email: "alice@example.com",
    has_password: false,
    claims_deployment: false,
    signs_in_with_a_provider: false,
    ...overrides,
  }
}

describe("passwordForm", () => {
  it("models an identity that already holds a password as change_password", () => {
    const shape = passwordFormShape(
      caller({ has_password: true, signs_in_with_a_provider: true }),
    )

    expect(shape).toEqual({
      kind: "change_password",
      email: "alice@example.com",
      needsEmail: false,
    })
    expect(canSetPassword(shape)).toBe(true)
    expect(passwordAction(shape)).toBe("Change password")
    expect(passwordSummary(shape)).toContain("Changing it ends")
    expect(passwordDialogDescription(shape)).toContain(
      "You stay signed in here",
    )
  })

  it("models an unclaimed operator as claim_deployment", () => {
    const withEmail = passwordFormShape(
      caller({ claims_deployment: true, email: "op@example.com" }),
    )
    expect(withEmail).toEqual({
      kind: "claim_deployment",
      email: "op@example.com",
      needsEmail: false,
    })
    expect(canSetPassword(withEmail)).toBe(true)
    expect(passwordAction(withEmail)).toBe("Claim this deployment")
    expect(passwordSummary(withEmail)).toContain("sign in as op@example.com")
    expect(passwordDialogDescription(withEmail)).toContain("op@example.com")

    const withoutEmail = passwordFormShape(
      caller({ claims_deployment: true, email: null }),
    )
    expect(withoutEmail).toEqual({
      kind: "claim_deployment",
      email: undefined,
      needsEmail: true,
    })
    expect(passwordSummary(withoutEmail)).toContain("Set an address")
    expect(passwordDialogDescription(withoutEmail)).toContain(
      "address and password",
    )
  })

  it("models a provider-only identity as provider_managed", () => {
    const shape = passwordFormShape(caller({ signs_in_with_a_provider: true }))

    expect(shape).toEqual({
      kind: "provider_managed",
      email: "alice@example.com",
    })
    expect(canSetPassword(shape)).toBe(false)
    expect(passwordSummary(shape)).toContain("connected account")
    expect(passwordAction(shape)).toBe("")
    expect(passwordDialogDescription(shape)).toBe("")
  })

  it("models an identity with no password and no provider as add_password", () => {
    const shape = passwordFormShape(caller({ email: null }))

    expect(shape).toEqual({
      kind: "add_password",
      email: undefined,
      needsEmail: true,
    })
    expect(canSetPassword(shape)).toBe(true)
    expect(passwordAction(shape)).toBe("Set a password")
    expect(passwordSummary(shape)).toContain("no dashboard password")
    expect(passwordDialogDescription(shape)).toContain("second way in")
  })
})
