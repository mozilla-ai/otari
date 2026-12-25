// @vitest-environment jsdom
import { describe, expect, it } from "vitest"
import type { ModelObject } from "@/client"
import { pickCodingModels } from "./codingModels"
import { openCodeConfig } from "./openCode"

const url = "https://gateway.example/api/v1"
const row: ModelObject = {
  id: "deepseek/deepseek-v4.1-flash-1214",
  type: "chat",
  created: 0,
  object: "model",
  owned_by: "vendor",
  deployment_managed: false,
  pricing_source: "configured",
  context_window: 1_000_000,
  max_output_tokens: 32_000,
  architecture: {
    input_modalities: ["text", "image", "bad"],
    output_modalities: ["text"],
  },
  supported_parameters: ["reasoning", "tools"],
  reasoning: { supported_efforts: ["high", "{file:secret}"] },
}
const pricing = {
  unit: "token",
  input_price_per_million: 0.3,
  output_price_per_million: 1.2,
  cache_read_price_per_million: 0.03,
  cache_write_price_per_million: 0,
} as const

describe("OpenCode configuration", () => {
  it("writes every coding model with metadata in catalog order", () => {
    const rows = Array.from({ length: 198 }, (_, i) => ({
      ...row,
      id: `vendor/coder-${i}`,
      pricing,
    }))
    const picks = pickCodingModels(rows)
    const config = openCodeConfig(url, rows, picks)
    const models = JSON.parse(config?.code ?? "").provider.otari.models
    expect(config?.model).toBe(picks[0])
    expect(Object.keys(models)).toEqual(picks)
    expect(picks).toHaveLength(198)
    expect(models[picks[197] ?? ""].cost.output).toBe(1.2)
  })

  it("includes new chat models after the preferred models without interpolating catalog text", () => {
    const catalog = [
      { ...row, pricing, name: "{file:secret}" },
      ...Array.from({ length: 10 }, (_, i) => ({
        ...row,
        id: `vendor/coder-${i}`,
      })),
      { ...row, id: "my/default", type: undefined },
      { ...row, id: "private", private_only: true },
      { ...row, id: "embedding", type: "embedding" as const },
      { ...row, id: "{env:SECRET}" },
      { ...row, id: "x;bad" },
    ]
    const config = openCodeConfig(url, catalog, [
      "removed",
      "my/default",
      ...pickCodingModels(catalog),
    ])
    expect(config?.model).toBe("my/default")
    expect(config?.code).not.toContain("secret")
    const provider = JSON.parse(config?.code ?? "").provider.otari
    expect(provider.options).toEqual({
      baseURL: url,
      apiKey: "{env:OTARI_API_KEY}",
    })
    expect(Object.keys(provider.models)).toHaveLength(12)
    expect(provider.models[row.id]).toEqual({
      cost: { input: 0.3, output: 1.2, cache_read: 0.03, cache_write: 0 },
      limit: { context: 1_000_000, output: 32_000 },
      modalities: { input: ["text", "image"], output: ["text"] },
      attachment: true,
      reasoning: true,
      tool_call: true,
      variants: { high: { reasoningEffort: "high" } },
    })
  })

  it("keeps the display name out of the config and summarizes the model in the command", () => {
    const config = openCodeConfig(
      url,
      [
        { ...row, id: "private", private_only: true },
        { ...row, name: "DeepSeek Flash", pricing },
        { ...row, id: "another" },
      ],
      ["private", row.id],
    )
    const provider = JSON.parse(config?.code ?? "").provider.otari
    expect(config?.summary).toEqual({
      model: config?.model,
      name: "DeepSeek Flash",
      baseURL: provider.options.baseURL,
      metadata: provider.models[row.id],
    })
    expect(config?.code).not.toContain("DeepSeek Flash")
  })

  it("leaves out invalid limits, unsupported tiers and non-token prices", () => {
    const config = openCodeConfig(
      url,
      [
        {
          ...row,
          pricing: { ...pricing, unit: "request" },
          max_output_tokens: undefined,
        },
        { ...row, id: "unknown", pricing, pricing_source: "none" },
        {
          ...row,
          id: "tier",
          pricing: {
            ...pricing,
            pricing_tiers: [
              { min_input_tokens: 10, input_price_per_million: 2 },
            ],
          },
        },
        {
          ...row,
          id: "long",
          pricing: {
            ...pricing,
            pricing_tiers: [
              { min_input_tokens: 200_000, input_price_per_million: 2 },
            ],
          },
        },
      ],
      [row.id, "unknown", "tier", "long"],
    )
    const models = JSON.parse(config?.code ?? "").provider.otari.models
    expect(models[row.id].limit).toBeUndefined()
    for (const id of [row.id, "unknown", "tier"])
      expect(models[id].cost).toBeUndefined()
    expect(models.long.cost.context_over_200k).toMatchObject({
      input: 2,
      output: 1.2,
    })
    expect(openCodeConfig(url, [{ ...row, type: "image" }], [])).toBeUndefined()
  })
})

it("omits partial modalities and unknown capabilities, and only disables extra efforts on v1", () => {
  const partial = {
    ...row,
    supported_parameters: ["reasoning"],
    architecture: { input_modalities: ["image"], output_modalities: [] },
  }
  const read = (version: 1 | 2) => {
    const config = openCodeConfig(url, [partial], [row.id], version)
    return JSON.parse(config?.code ?? "{}").provider.otari.models[row.id]
  }
  const current = read(2)
  expect(current).not.toHaveProperty("modalities")
  expect(current).not.toHaveProperty("temperature")
  expect(current).not.toHaveProperty("tool_call")
  expect(current.variants.low).toBeUndefined()
  expect(read(1).variants.low).toEqual({ disabled: true })
  expect(read(1).variants.high).toEqual({ reasoningEffort: "high" })
})
