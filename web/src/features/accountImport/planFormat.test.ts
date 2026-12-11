import { describe, expect, it } from "vitest"
import {
  importPlan,
  keyItem,
  managementPlan,
  providerKeyItem,
} from "@/tests/accountImport"
import {
  formatLimit,
  formatMoney,
  foundLine,
  maskedTail,
  notReadLine,
} from "./planFormat"

describe("planFormat", () => {
  it("formats money the gateway sends as a decimal string", () => {
    expect(formatMoney("50.00")).toBe("$50")
    expect(formatMoney("1000.00")).toBe("$1,000")
    expect(formatMoney("31.20")).toBe("$31.20")
    expect(formatLimit("50.00", "monthly")).toBe("$50/month")
    expect(formatLimit("10", null)).toBe("$10 in total")
  })

  it("masks a label to its last four, the way the Providers table does", () => {
    expect(maskedTail("sk-or-v1-a1…a1b2")).toBe("••••a1b2")
  })

  it("says what one key's scan found, its limit included", () => {
    expect(foundLine(importPlan())).toBe("Found 1 key and its $50/month limit.")
  })

  it("counts what an organization scan found, across OpenRouter workspaces", () => {
    expect(
      foundLine(
        managementPlan({
          coverage: {
            read: [
              { entity: "keys", count: 2, workspace: "Default" },
              { entity: "keys", count: 1, workspace: "Research" },
              { entity: "provider_keys", count: 1, workspace: null },
              { entity: "credits", count: 1, workspace: null },
            ],
            not_read: [],
          },
          items: [
            keyItem("a"),
            keyItem("b"),
            keyItem("c"),
            providerKeyItem("openai"),
          ],
        }),
      ),
    ).toBe("Found 3 keys in 2 workspaces and 1 provider key.")
  })

  it("names only the reasons the page says nowhere else", () => {
    expect(
      notReadLine({
        read: [],
        not_read: [
          { entity: "presets", reason: "needs_management_key" },
          { entity: "guardrails", reason: "not_supported_yet" },
        ],
      }),
    ).toBe("")
    expect(
      notReadLine({
        read: [],
        not_read: [
          { entity: "keys", reason: "truncated" },
          { entity: "members", reason: "forbidden" },
        ],
      }),
    ).toBe("Couldn't read members (this key isn't allowed to).")
  })

  it("says a read that stopped at its cap found the first so many, and the rest stay", () => {
    expect(
      foundLine(
        managementPlan({
          coverage: {
            read: [
              { entity: "keys", count: 1500, workspace: "Default" },
              { entity: "keys", count: 500, workspace: "Research" },
              { entity: "provider_keys", count: 500, workspace: null },
            ],
            not_read: [
              { entity: "keys", reason: "truncated", limit: 2000 },
              { entity: "provider_keys", reason: "truncated", limit: 500 },
            ],
          },
          items: [keyItem("a")],
        }),
      ),
    ).toBe(
      "Found the first 2,000 keys in 2 workspaces and the first 500 provider keys. The rest stay at OpenRouter.",
    )
  })

  it("counts the provider keys a capped read kept, not the rows it read", () => {
    expect(
      foundLine(
        managementPlan({
          coverage: {
            read: [{ entity: "provider_keys", count: 499, workspace: null }],
            not_read: [
              { entity: "provider_keys", reason: "truncated", limit: 500 },
            ],
          },
          items: [keyItem("a")],
        }),
      ),
    ).toContain("the first 499 provider keys")
  })
})
