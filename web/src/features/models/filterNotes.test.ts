import { describe, expect, it } from "vitest"
import { filterRule } from "./filterNotes"

const NONE = {
  allowed_providers: null,
  blocked_providers: [],
  allowed_vendors: null,
  blocked_vendors: [],
}
const OFFERING = {
  provider: "tokenhub@sg",
  provider_type: "openai",
  credential: "hosted",
  filtered_by: "organization",
} as const

describe("filterRule", () => {
  it("names the maker rule where a provider rule also applies, as the gateway does", () => {
    const organization = {
      ...NONE,
      blocked_providers: ["tokenhub"],
      blocked_vendors: ["Z.ai"],
    }
    expect(
      filterRule({ organization, workspace: NONE }, OFFERING, "Z.ai"),
    ).toBe("maker-blocked")
  })

  it("names the provider rule for a region of a blocked provider", () => {
    const organization = { ...NONE, blocked_providers: ["tokenhub"] }
    expect(
      filterRule({ organization, workspace: NONE }, OFFERING, "Z.ai"),
    ).toBe("blocked")
  })
})
