import { describe, expect, it } from "vitest"

import type { CatalogModelSummary } from "@/client"
import {
  activeFilterCount,
  CATALOG_URL_DEFAULTS,
  type CatalogListState,
  type CatalogUrlKey,
  catalogListFromUrl,
  catalogListToUrl,
  catalogRequest,
  catalogUrlChanges,
  credentialLabel,
  dataLocationOptions,
  EMPTY_CATALOG_LIST,
  EMPTY_FILTERS,
  hostedInLabel,
  listedPrices,
  listedRate,
  makerKeyOf,
  modelTypeOptions,
  priceSourceLabel,
  providerOptions,
  SOVEREIGNTY_LABELS,
  sovereigntyLabel,
  vendorOptions,
} from "@/features/models/catalog"

function model(
  overrides: Partial<CatalogModelSummary> & Pick<CatalogModelSummary, "id">,
): CatalogModelSummary {
  return {
    name: overrides.id,
    vendor: null,
    family: null,
    capabilities: {
      reasoning: false,
      tool_call: false,
      structured_output: false,
      attachment: false,
      temperature: false,
    },
    input_modalities: ["text"],
    output_modalities: ["text"],
    context_window: null,
    max_output_tokens: null,
    release_date: null,
    knowledge_cutoff: null,
    open_weights: false,
    deprecated: false,
    offering_count: 1,
    provider_count: 1,
    providers: ["openai"],
    selector: null,
    resolves_to: null,
    selectors: ["openai:model"],
    price_sources: [],
    unpriced_count: 0,
    discovered: true,
    min_input_price_per_million: null,
    min_output_price_per_million: null,
    ...overrides,
  }
}

const GLM = model({
  id: "z-ai/glm-5.3",
  name: "GLM-5.3",
  vendor: "Z.ai",
  capabilities: {
    reasoning: true,
    tool_call: true,
    structured_output: false,
    attachment: false,
    temperature: true,
  },
  context_window: 200_000,
  release_date: "2026-07-01",
  providers: ["fireworks", "nebius"],
  provider_count: 2,
  offering_count: 2,
  selector: "z-ai/glm-5.3",
  resolves_to: "nebius:zai-org/GLM-5.3",
  selectors: [
    "fireworks:accounts/fireworks/models/glm-5p3",
    "nebius:zai-org/GLM-5.3",
  ],
  price_sources: ["defaults", "deployment"],
  price_unit: "token",
  min_input_price_per_million: 0.5,
  min_output_price_per_million: 2,
})
const LOCAL = model({ id: "qwen3-32b", providers: ["home_lab"] })

const ANY = {
  ...EMPTY_FILTERS,
}

describe("catalogRequest", () => {
  it("maps the complete filter state and page to the API", () => {
    expect(
      catalogRequest(
        {
          ...ANY,
          query: "  moonshot  ",
          providers: ["nebius", "fireworks"],
          vendors: [""],
          types: ["video", "image"],
          inputModalities: ["text", "image"],
          outputModalities: ["audio"],
          capabilities: ["reasoning", "tool_call"],
          minContext: 128000,
          maxInput: 3,
          pricing: "custom",
          source: "discovered",
          zeroDataRetention: true,
          dataLocations: ["US", "EU"],
          releasedWithinDays: 365,
        },
        "input",
        "desc",
        2,
        25,
      ),
    ).toEqual({
      search: "moonshot",
      provider: ["fireworks", "nebius"],
      vendor: [""],
      type: ["image", "video"],
      input_modality: ["image", "text"],
      output_modality: ["audio"],
      capability: ["reasoning", "tool_call"],
      min_context: 128000,
      max_input: 3,
      pricing: "custom",
      source: "discovered",
      zero_data_retention: true,
      data_location: ["EU", "US"],
      released_within_days: 365,
      sort: "input",
      direction: "desc",
      skip: 50,
      limit: 25,
      include_facets: true,
    })
  })

  it("omits inactive numeric filters and blank search", () => {
    const params = catalogRequest(ANY, "name", "asc", 0, 25)
    expect(params.search).toBeUndefined()
    expect(params.min_context).toBeUndefined()
    expect(params.max_input).toBeUndefined()
    expect(params.released_within_days).toBeUndefined()
    expect(params.zero_data_retention).toBeUndefined()
    expect(params.data_location).toEqual([])
  })
})

// Reads a query the way `useUrlState` does: a missing key is its default, and a
// blank value is no value.
function readQuery(params: URLSearchParams) {
  return {
    get: (key: CatalogUrlKey) => params.get(key) ?? CATALOG_URL_DEFAULTS[key],
    getAll: (key: CatalogUrlKey) => params.getAll(key).filter(Boolean),
    getNumber: (key: CatalogUrlKey) =>
      Number.parseInt(params.get(key) ?? CATALOG_URL_DEFAULTS[key], 10),
  }
}

function writeQuery(list: CatalogListState): URLSearchParams {
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(catalogListToUrl(list))) {
    for (const one of Array.isArray(value) ? value : [value]) {
      params.append(key, String(one))
    }
  }
  return params
}

describe("the list's URL", () => {
  it("round-trips every filter, both sorts and the page", () => {
    const list: CatalogListState = {
      filters: {
        query: "glm",
        inputModalities: ["image"],
        outputModalities: ["text"],
        providers: ["fireworks", "nebius"],
        vendors: ["", "Z.ai"],
        types: ["chat", "embedding"],
        capabilities: ["reasoning"],
        minContext: 128_000,
        maxInput: 3,
        pricing: "priced",
        source: "discovered",
        zeroDataRetention: true,
        dataLocations: ["DE", "EU", "GLOBAL"],
        releasedWithinDays: 365,
      },
      sort: "name",
      tableSort: { column: "input", direction: "desc" },
      page: 2,
      pageSize: 50,
    }
    expect(catalogListFromUrl(readQuery(writeQuery(list)))).toEqual(list)
  })

  it("drops a data location the rail does not offer, so it never reaches the query", () => {
    const list = catalogListFromUrl(
      readQuery(new URLSearchParams("data_location=DE&data_location=Atlantis")),
    )
    expect(list.filters.dataLocations).toEqual(["DE"])
  })

  it("reads a hand-typed data location in any case, trimmed", () => {
    const list = catalogListFromUrl(
      readQuery(new URLSearchParams("data_location=de&data_location=%20eu%20")),
    )
    expect(list.filters.dataLocations).toEqual(["DE", "EU"])
  })

  it("removes a hand-typed data location from the URL when it is cleared", () => {
    const seen = {
      ...EMPTY_CATALOG_LIST,
      filters: { ...EMPTY_FILTERS, dataLocations: ["DE", "SG"] },
    }
    const cleared = {
      ...seen,
      filters: { ...seen.filters, dataLocations: ["SG"] },
    }
    // The URL spells the pick `de`, with padding, and a location added elsewhere.
    expect(
      catalogUrlChanges(seen, cleared, {
        data_location: [" de ", "SG", "fr"],
      }),
    ).toEqual({ data_location: ["SG", "FR"] })
  })

  it("counts each picked data location as a narrowing choice", () => {
    expect(
      activeFilterCount({ ...EMPTY_FILTERS, dataLocations: ["DE", "US"] }),
    ).toBe(2)
  })

  it("names only the params that changed", () => {
    const from = {
      ...EMPTY_CATALOG_LIST,
      filters: { ...EMPTY_FILTERS, query: "gl" },
    }
    const to = {
      ...from,
      filters: { ...from.filters, capabilities: ["reasoning"] },
      page: 0,
    }
    expect(catalogUrlChanges(from, to, { q: "glm" })).toEqual({
      capability: ["reasoning"],
    })
  })

  it("drops a kind the API does not know, so it never reaches the query", () => {
    const list = catalogListFromUrl(
      readQuery(new URLSearchParams("type=image&type=hologram")),
    )
    expect(list.filters.types).toEqual(["image"])
  })

  it("adds and removes only this change's values in a repeated param", () => {
    // The URL already holds a change the rendered list has not caught up with.
    const seen = {
      ...EMPTY_CATALOG_LIST,
      filters: { ...EMPTY_FILTERS, inputModalities: ["pdf"] },
    }
    const latest = { input: ["pdf", "text"] }
    const addImage = {
      ...seen,
      filters: { ...seen.filters, inputModalities: ["pdf", "image"] },
    }
    expect(catalogUrlChanges(seen, addImage, latest)).toEqual({
      input: ["pdf", "text", "image"],
    })
    const dropPdf = {
      ...seen,
      filters: { ...seen.filters, inputModalities: [] },
    }
    expect(catalogUrlChanges(seen, dropPdf, latest)).toEqual({
      input: ["text"],
    })
  })
})

describe("makerKeyOf", () => {
  it("reads the vendor slug off the catalog id", () => {
    // The gateway builds the id as `vendor_slug(vendor)/slug`, so the prefix is
    // the normalized vendor. Taking it beats reimplementing those rules here:
    // `Z.ai` normalizes to `z-ai`, which no obvious slug function would guess.
    expect(makerKeyOf(GLM)).toBe("z-ai")
  })

  it("has no key for a model whose maker is unknown", () => {
    // No vendor means the gateway added no prefix, so there is nothing to read.
    expect(makerKeyOf(LOCAL)).toBeUndefined()
  })

  it("needs both halves before it trusts a prefix", () => {
    // A vendor with no separator in the id is not a shape the gateway produces,
    // so it yields nothing rather than a guess at where the slug ends.
    expect(makerKeyOf({ id: "glm-5.3", vendor: "Z.ai" })).toBeUndefined()
    // And a slash with no vendor is a model whose name simply has one in it.
    expect(makerKeyOf({ id: "org/model", vendor: null })).toBeUndefined()
  })
})

describe("options", () => {
  it("lists vendors with the unknown bucket named", () => {
    // `markKey` is the vendor slug a mark is keyed on, carried alongside because
    // the filter matches on the display string and only a row knows both.
    expect(
      vendorOptions([
        { value: "Z.ai", vendor_slug: "z-ai" },
        { value: "", vendor_slug: null },
      ]),
    ).toEqual([
      { value: "", label: "Unknown vendor", markKey: undefined },
      { value: "Z.ai", label: "Z.ai", markKey: "z-ai" },
    ])
  })

  it("names each kind the catalog holds, in the order the API gives", () => {
    expect(modelTypeOptions(["chat", "image", "transcription"])).toEqual([
      { value: "chat", label: "Chat" },
      { value: "image", label: "Image generation" },
      { value: "transcription", label: "Transcription" },
    ])
  })

  it("lists every provider instance once", () => {
    expect(
      providerOptions(["fireworks", "nebius"]).map((o) => o.value),
    ).toEqual(["fireworks", "nebius"])
  })

  it("counts the choices in force, and not the search", () => {
    expect(activeFilterCount(ANY)).toBe(0)
    expect(
      activeFilterCount({
        ...ANY,
        query: "glm",
        outputModalities: ["text"],
        providers: ["nebius", "fireworks"],
        types: ["video"],
        minContext: 32_000,
        pricing: "custom",
      }),
    ).toBe(6)
  })
})

describe("credentialLabel", () => {
  it("names whose key serves the offering", () => {
    expect(credentialLabel("organization")).toBe("org key")
    expect(credentialLabel("hosted")).toBe("hosted")
    expect(credentialLabel("deployment")).toBe("deployment")
  })
})

describe("priceSourceLabel", () => {
  it("names the rung, and the absence of one", () => {
    expect(priceSourceLabel("organization")).toBe("your rate")
    expect(priceSourceLabel("deployment")).toBe("custom")
    expect(priceSourceLabel("defaults")).toBe("default")
    expect(priceSourceLabel(null)).toBe("not priced")
  })
})

describe("sovereigntyLabel", () => {
  it("names each sovereignty level and falls back to Not sovereign", () => {
    expect(SOVEREIGNTY_LABELS).toEqual({
      1: "Not sovereign",
      2: "Canadian hosted",
      3: "Sovereign hosting",
      4: "Sovereign model",
    })
    expect(sovereigntyLabel(1)).toBe("Not sovereign")
    expect(sovereigntyLabel(2)).toBe("Canadian hosted")
    expect(sovereigntyLabel(3)).toBe("Sovereign hosting")
    expect(sovereigntyLabel(4)).toBe("Sovereign model")
    expect(sovereigntyLabel(0)).toBe("Not sovereign")
  })
})

describe("the listed price", () => {
  const priced = {
    offering_count: 2,
    unpriced_count: 0,
    min_input_price_per_million: 0.5,
    min_output_price_per_million: 2,
  }

  it("names a token price per million of each direction", () => {
    const tokens = { ...priced, price_unit: "token" as const }
    expect(listedPrices(tokens)).toEqual([
      "$0.50/M input tokens",
      "$2.00/M output tokens",
    ])
    expect(listedRate(tokens, "input")).toBe("from $0.50 / 1M")
    expect(listedRate(tokens, "output")).toBe("from $2.00 / 1M")
  })

  it("names a price in another unit once, in that unit", () => {
    const images = {
      ...priced,
      price_unit: "image" as const,
      min_input_price_per_million: 40_000,
      min_output_price_per_million: 0,
    }
    expect(listedPrices(images)).toEqual(["$0.04 per image"])
    expect(listedRate(images, "input")).toBe("from $0.04 per image")
    expect(listedRate(images, "output")).toBe("—")
  })

  it("shows no number for offerings priced in different units", () => {
    const mixed = {
      ...priced,
      price_unit: null,
      min_input_price_per_million: null,
      min_output_price_per_million: null,
    }
    expect(listedPrices(mixed)).toEqual(["priced in several units"])
    expect(listedRate(mixed, "input")).toBe("several units")
    expect(listedRate(mixed, "output")).toBe("—")
  })

  it("says a model nobody priced is unpriced", () => {
    const unpriced = {
      ...priced,
      unpriced_count: 2,
      price_unit: null,
      min_input_price_per_million: null,
      min_output_price_per_million: null,
    }
    expect(listedPrices(unpriced)).toEqual(["unpriced"])
    expect(listedRate(unpriced, "input")).toBe("—")
  })
})

describe("dataLocationOptions", () => {
  const codes = (...args: Parameters<typeof dataLocationOptions>) =>
    dataLocationOptions(...args).map((option) => option.value)

  it("offers the catalog's locations by name, Global and the union first", () => {
    expect(codes(["US", "GLOBAL", "DE", "JP"], [])).toEqual([
      "GLOBAL",
      "EU",
      "DE",
      "JP",
      "US",
    ])
    expect(dataLocationOptions(["JP"], []).map((o) => o.label)).toEqual([
      "Japan",
    ])
  })

  it("adds the European Union whenever a member state is in the catalog", () => {
    expect(codes(["DE"], [])).toEqual(["EU", "DE"])
    expect(codes(["EU"], [])).toEqual(["EU"])
    expect(codes(["US", "JP"], [])).toEqual(["JP", "US"])
  })

  it("keeps a pick the catalog no longer has, so it can be unticked", () => {
    expect(codes(["US"], ["FR"])).toEqual(["EU", "FR", "US"])
  })

  it("treats a missing facet as empty", () => {
    expect(codes(undefined, [])).toEqual([])
  })
})

describe("hostedInLabel", () => {
  it("names nothing for a model with no declared location", () => {
    expect(hostedInLabel([], [])).toBeNull()
    expect(hostedInLabel(undefined, [])).toBeNull()
  })

  it("lists up to three by name, in the rail's order", () => {
    expect(hostedInLabel(["US", "DE"], [])).toBe(
      "Hosted in Germany, United States",
    )
    expect(hostedInLabel(["US", "FR", "EU", "GLOBAL"], [])).toBe(
      "Hosted in Global, European Union, France +1 more",
    )
  })

  it("counts the rest past three", () => {
    expect(hostedInLabel(["US", "DE", "FR", "EU", "JP"], [])).toBe(
      "Hosted in European Union, France, Germany +2 more",
    )
  })

  it("leads with the locations a filter picked", () => {
    expect(hostedInLabel(["US", "DE", "FR", "EU", "JP"], ["JP"])).toBe(
      "Hosted in Japan, European Union, France +2 more",
    )
    // The union picked leads with every member state it admits.
    expect(hostedInLabel(["US", "DE", "JP"], ["EU"])).toBe(
      "Hosted in Germany, Japan, United States",
    )
  })
})
