import { describe, expect, it } from "vitest"

import {
  type AccessEntry,
  filterGroups,
  groupByProvider,
  summarizeGroups,
} from "@/features/workspaces/access/providerGroups"

function entry(overrides: Partial<AccessEntry> = {}): AccessEntry {
  const provider = overrides.provider ?? "openai"
  return {
    id: "id",
    provider,
    label: provider,
    name: "openai / Production",
    isCustomized: false,
    isOff: false,
    ...overrides,
  }
}

const ENTRIES = [
  entry({ id: "a", provider: "openai", name: "openai / Production" }),
  entry({
    id: "b",
    provider: "anthropic",
    name: "anthropic / team",
    isCustomized: true,
  }),
  entry({ id: "c", provider: "openai", name: "openai / Staging", isOff: true }),
  entry({ id: "d", provider: "mistral", name: "mistral" }),
  entry({
    id: "e",
    provider: "deepinfra",
    label: "DeepInfra",
    name: "deepinfra",
  }),
]

describe("groupByProvider", () => {
  it("folds each provider's sources into one group, in name order", () => {
    expect(
      groupByProvider(ENTRIES).map((group) => [
        group.provider,
        group.entries.map((member) => member.id),
      ]),
    ).toEqual([
      ["anthropic", ["b"]],
      ["deepinfra", ["e"]],
      ["mistral", ["d"]],
      ["openai", ["a", "c"]],
    ])
  })
})

describe("filterGroups", () => {
  const groups = groupByProvider(ENTRIES)

  it("keeps a whole group when the query names its provider", () => {
    expect(
      filterGroups(groups, "OPEN", "all").map((group) => group.entries.length),
    ).toEqual([2])
  })

  it("finds a provider by its name however it is spaced or cased", () => {
    for (const query of ["Deep Infra", "deepinfra", "DEEP-INFRA"]) {
      expect(
        filterGroups(groups, query, "all").map((group) => group.label),
      ).toEqual(["DeepInfra"])
    }
  })

  it("keeps only the key a query names", () => {
    expect(
      filterGroups(groups, "staging", "all").flatMap((group) =>
        group.entries.map((member) => member.id),
      ),
    ).toEqual(["c"])
  })

  it("narrows to what was customized or switched off", () => {
    const ids = (filter: "customized" | "off") =>
      filterGroups(groups, "", filter).flatMap((group) =>
        group.entries.map((member) => member.id),
      )
    expect(ids("customized")).toEqual(["b"])
    expect(ids("off")).toEqual(["c"])
  })
})

describe("summarizeGroups", () => {
  it("counts providers and leaves out what is zero", () => {
    expect(summarizeGroups(groupByProvider(ENTRIES))).toBe(
      "4 providers · 1 customized · 1 off",
    )
    expect(summarizeGroups(groupByProvider([entry()]))).toBe("1 provider")
  })

  it("counts only the groups a search leaves, out of all of them", () => {
    const groups = groupByProvider(ENTRIES)
    expect(
      summarizeGroups(filterGroups(groups, "deep", "all"), groups.length),
    ).toBe("1 of 4 providers")
  })
})
