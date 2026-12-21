import { describe, expect, it } from "vitest"

import {
  clippedList,
  countOf,
  excludesProvider,
  exclusionNote,
  filterOptions,
  filterPayload,
  filtersSummary,
  foldName,
  hasFilters,
  hostedName,
  impactLine,
  keysTurnedOff,
  labelOf,
  matchesSearch,
  modeFilters,
  modeHasItems,
  namedList,
  providerExclusion,
  refusesEverything,
  restrictionMode,
  storedFilters,
  truncateLabel,
  withList,
} from "@/features/workspaces/access/providerFilters"

const NONE = storedFilters(undefined)

describe("countOf", () => {
  it("takes the singular for one and the plural otherwise", () => {
    expect(countOf(1, "model")).toBe("1 model")
    expect(countOf(0, "model")).toBe("0 models")
    expect(countOf(1288, "provider")).toBe("1,288 providers")
    expect(countOf(3, "selected", "selected")).toBe("3 selected")
  })
})

describe("truncateLabel", () => {
  it("keeps a short label whole", () => {
    expect(truncateLabel("Amazon Bedrock")).toEqual({
      text: "Amazon Bedrock",
      isTruncated: false,
    })
  })

  it("cuts a long label near 32 characters", () => {
    const { text, isTruncated } = truncateLabel(
      "Hugging Face Inference Endpoints (aws-us-east-1)",
    )
    expect(isTruncated).toBe(true)
    expect(text.length).toBeLessThanOrEqual(32)
    expect(text.endsWith("…")).toBe(true)
  })
})

describe("namedList", () => {
  it("joins up to the limit with a final and", () => {
    expect(namedList([], 3)).toBe("")
    expect(namedList(["Mistral"], 3)).toBe("Mistral")
    expect(namedList(["Mistral", "Verda"], 3)).toBe("Mistral and Verda")
    expect(namedList(["A", "B", "C"], 3)).toBe("A, B and C")
  })

  it("names three and counts the rest", () => {
    expect(namedList(["A", "B", "C", "D", "E"], 3)).toBe("A, B, C and 2 more")
  })
})

describe("clippedList", () => {
  it("names two then +N more", () => {
    expect(clippedList(["A", "B"], 2)).toBe("A, B")
    expect(clippedList(["A", "B", "C", "D", "E", "F", "G"], 2)).toBe(
      "A, B +5 more",
    )
  })
})

describe("foldName", () => {
  it("lowercases and folds a region-pinned name to its provider", () => {
    expect(foldName(hostedName(" Bedrock@us-east-2 "))).toBe("bedrock")
    expect(foldName("Team@Prod")).toBe("team@prod")
    expect(foldName("OpenAI")).toBe("openai")
  })
})

describe("storedFilters and hasFilters", () => {
  it("reads an empty allowed list as unset", () => {
    const filters = storedFilters({
      allowed_providers: [],
      blocked_providers: [],
    })
    expect(filters.allowed_providers).toBeNull()
    expect(hasFilters(filters)).toBe(false)
  })

  it("is set by any list", () => {
    expect(hasFilters({ ...NONE, blocked_vendors: ["meta"] })).toBe(true)
    expect(hasFilters({ ...NONE, allowed_providers: ["mistral"] })).toBe(true)
  })
})

describe("excludesProvider", () => {
  it("excludes a blocked provider, region-pinned names included", () => {
    const filters = { ...NONE, blocked_providers: ["bedrock"] }
    expect(excludesProvider(filters, hostedName("bedrock@eu-central-1"))).toBe(
      true,
    )
    expect(excludesProvider(filters, "mistral")).toBe(false)
  })

  it("excludes every provider an allowed list leaves out", () => {
    const filters = { ...NONE, allowed_providers: ["mistral"] }
    expect(excludesProvider(filters, "Mistral")).toBe(false)
    expect(excludesProvider(filters, "deepinfra")).toBe(true)
  })

  it("excludes nothing when no list is set", () => {
    expect(excludesProvider(NONE, "openai")).toBe(false)
  })
})

describe("providerExclusion", () => {
  it("matches a key by its slug or by its provider type", () => {
    const one = { ...NONE, blocked_providers: ["openai-team"] }
    expect(providerExclusion(one, "openai-team", "openai")).toBe("blocked")
    expect(providerExclusion(one, "openai-research", "openai")).toBeNull()
    const every = { ...NONE, blocked_providers: ["openai"] }
    expect(providerExclusion(every, "openai-research", "openai")).toBe(
      "blocked",
    )
  })

  it("says an allow list keeps out what it does not name", () => {
    const filters = { ...NONE, allowed_providers: ["openai-team"] }
    expect(providerExclusion(filters, "openai-team", "openai")).toBeNull()
    expect(providerExclusion(filters, "deepseek-custom", "deepseek")).toBe(
      "allowed",
    )
    expect(exclusionNote("allowed")).toBe("Not on allowed providers")
    expect(exclusionNote("blocked")).toBe("Blocked by organization filters")
  })
})

describe("keysTurnedOff", () => {
  const options = [
    {
      name: "openai-team",
      label: "OpenAI · Team",
      modelCount: 3,
      providerType: "openai",
      sources: ["own_key" as const],
    },
    {
      name: "openai-research",
      label: "OpenAI · Research",
      modelCount: 2,
      providerType: "openai",
      sources: ["own_key" as const],
    },
    {
      name: "groq-cloud",
      label: "groq-cloud",
      modelCount: 9,
      sources: ["hosted" as const],
    },
  ]

  it("keeps all keys named by their provider type", () => {
    expect(keysTurnedOff(options, ["OpenAI"])).toEqual([])
  })

  it("names every key an allow list leaves off", () => {
    expect(keysTurnedOff(options, ["groq-cloud", "OpenAI-Team"])).toEqual([
      "OpenAI · Research",
    ])
  })

  it("turns nothing off while the list is empty", () => {
    expect(keysTurnedOff(options, [])).toEqual([])
  })
})

describe("matchesSearch", () => {
  it("ignores case, spaces and punctuation", () => {
    expect(matchesSearch("Deep Infra", "DeepInfra")).toBe(true)
    expect(matchesSearch("team", "openai-team", "OpenAI · Team")).toBe(true)
    expect(matchesSearch("groq", "DeepInfra")).toBe(false)
  })
})

describe("impactLine", () => {
  it("says how many are kept and how many are refused", () => {
    expect(impactLine(77, 365, "Platform")).toBe(
      "Platform keeps 77 of 365 models. Requests for the other 288 will be refused.",
    )
  })

  it("says nothing about refusals when none is refused", () => {
    expect(impactLine(365, 365, "Platform")).toBe(
      "Platform keeps 365 of 365 models.",
    )
    expect(impactLine(1, 1, "Platform")).toBe("Platform keeps 1 of 1 model.")
  })

  it("says every request is refused when nothing is kept", () => {
    expect(impactLine(0, 1, "Platform")).toBe(
      "Platform keeps 0 of 1 model. Every request will be refused.",
    )
  })

  it("has nothing to count without models", () => {
    expect(impactLine(0, 0, "Platform")).toBe("Platform reaches no models yet.")
  })
})

describe("refusesEverything", () => {
  it("holds only when models exist and none is kept", () => {
    expect(refusesEverything({ kept_models: 0, total_models: 4 })).toBe(true)
    expect(refusesEverything({ kept_models: 0, total_models: 0 })).toBe(false)
    expect(refusesEverything({ kept_models: 1, total_models: 4 })).toBe(false)
  })
})

describe("filterOptions", () => {
  const preview = {
    total_models: 3,
    kept_models: 3,
    providers: [
      {
        name: "deepinfra",
        display_name: "Deep Infra",
        sources: ["hosted" as const],
        model_count: 140,
      },
    ],
    vendors: [{ name: "Z.ai", model_count: 2 }],
  }

  it("keeps a stored name the preview no longer offers", () => {
    const options = filterOptions(preview, "providers", ["deepinfra", "xai"])
    // A hosted provider reads as it does on every other page, not as models.dev names it.
    expect(options.map((option) => option.label)).toEqual(["DeepInfra", "xAI"])
    expect(options[1].modelCount).toBeNull()
  })

  it("matches a lowercased stored maker to the catalog's casing", () => {
    const options = filterOptions(preview, "vendors", ["z.ai"])
    expect(options).toHaveLength(1)
    expect(labelOf(options, "vendors", "z.ai")).toBe("Z.ai")
  })
})

describe("filtersSummary", () => {
  it("names three allowed providers, then how many more", () => {
    expect(
      filtersSummary(
        {
          ...NONE,
          allowed_providers: ["mistral", "nebius", "ovhcloud", "verda", "groq"],
        },
        288,
      ),
    ).toBe(
      "Prices come from your organization's allowed providers only: Mistral AI, Nebius, OVHcloud and 2 more. 288 models are hidden.",
    )
  })

  it("says what the blocked lists keep out", () => {
    expect(
      filtersSummary(
        { ...NONE, blocked_providers: ["bedrock"], blocked_vendors: ["meta"] },
        1,
        (name) => (name === "meta" ? "Meta" : name),
      ),
    ).toBe(
      "Your organization blocks Amazon Bedrock. Your organization blocks models by Meta. 1 model is hidden.",
    )
  })
})

describe("restriction mode", () => {
  it("starts on only allow when either allowed list is set", () => {
    expect(restrictionMode(NONE)).toBe("allow_all_except")
    expect(restrictionMode({ ...NONE, blocked_providers: ["bedrock"] })).toBe(
      "allow_all_except",
    )
    expect(restrictionMode({ ...NONE, allowed_providers: ["mistral"] })).toBe(
      "only_allow",
    )
    expect(restrictionMode({ ...NONE, allowed_vendors: ["meta"] })).toBe(
      "only_allow",
    )
  })

  it("knows whether the active mode holds any names", () => {
    expect(modeHasItems("allow_all_except", NONE)).toBe(false)
    expect(modeHasItems("only_allow", NONE)).toBe(false)
    expect(
      modeHasItems("allow_all_except", {
        ...NONE,
        blocked_vendors: ["meta"],
      }),
    ).toBe(true)
    expect(
      modeHasItems("only_allow", { ...NONE, allowed_providers: ["mistral"] }),
    ).toBe(true)
  })

  it("clears the opposite side from the stored view and the request", () => {
    const mixed = {
      allowed_providers: ["mistral"],
      blocked_providers: ["bedrock"],
      allowed_vendors: null,
      blocked_vendors: ["meta"],
    }
    expect(modeFilters("only_allow", mixed)).toEqual({
      ...mixed,
      blocked_providers: [],
      blocked_vendors: [],
    })
    expect(filterPayload("only_allow", mixed)).toEqual({
      allowed_providers: ["mistral"],
      allowed_vendors: null,
      blocked_providers: null,
      blocked_vendors: null,
    })
    expect(filterPayload("allow_all_except", mixed)).toEqual({
      allowed_providers: null,
      allowed_vendors: null,
      blocked_providers: ["bedrock"],
      blocked_vendors: ["meta"],
    })
  })

  it("replaces one list and clears an empty allowed list", () => {
    const filters = { ...NONE, blocked_providers: ["bedrock"] }
    expect(withList(filters, "providers", "blocked", [])).toEqual({
      ...filters,
      blocked_providers: [],
    })
    expect(withList(filters, "providers", "allowed", ["mistral"])).toEqual({
      ...filters,
      allowed_providers: ["mistral"],
    })
    expect(
      withList(
        { ...filters, allowed_providers: ["mistral"] },
        "providers",
        "allowed",
        [],
      ),
    ).toEqual({ ...filters, allowed_providers: null })
  })
})
