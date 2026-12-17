import type { ModelObject } from "@/client"
import { isChatModel } from "./codingModels"

const modalities = ["text", "image", "audio", "video", "pdf"]
const efforts = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]

type Pricing = NonNullable<ModelObject["pricing"]>
type Tier = NonNullable<Pricing["pricing_tiers"]>[number]

type TokenRates = {
  input: number
  output: number
  cache_read?: number
  cache_write?: number
}

function rates(pricing: Pricing | Tier) {
  const result: Partial<TokenRates> = {}
  for (const field of [
    "input",
    "output",
    "cache_read",
    "cache_write",
  ] as const) {
    const value = pricing[`${field}_price_per_million`]
    if (
      typeof value === "number" &&
      value >= 0 &&
      value <= Number.MAX_SAFE_INTEGER
    )
      result[field] = value
  }
  return result
}

function cost({
  pricing,
  pricing_source,
}: ModelObject): (TokenRates & { context_over_200k?: TokenRates }) | undefined {
  if (
    pricing?.unit !== "token" ||
    pricing_source === "none" ||
    pricing_source === "dynamic"
  )
    return
  const { input, output, ...cache } = rates(pricing)
  if (input === undefined || output === undefined) return
  const base = { input, output, ...cache }
  const tiers = pricing.pricing_tiers ?? []
  if (tiers.length === 0) return base
  // Only this threshold is representable in OpenCode.
  const tier = tiers[0]
  if (tiers.length !== 1 || tier?.min_input_tokens !== 200_000) return
  const overrides = rates(tier)
  if (Object.keys(overrides).length)
    return { ...base, context_over_200k: { ...base, ...overrides } }
}

function listed(
  values: readonly string[] | null | undefined,
  allowed: readonly string[],
): string[] | undefined {
  const result = allowed.filter(
    (value) => Array.isArray(values) && values.includes(value),
  )
  return result.length ? result : undefined
}

function metadata(row: ModelObject) {
  const {
    context_window: context,
    max_output_tokens: output,
    architecture,
    reasoning,
  } = row
  const params =
    Array.isArray(row.supported_parameters) &&
    row.supported_parameters.every((p) => typeof p === "string")
      ? row.supported_parameters
      : undefined
  const input = listed(architecture?.input_modalities, modalities)
  const out = listed(architecture?.output_modalities, modalities)
  const levels = listed(reasoning?.supported_efforts, efforts) ?? []
  return {
    limit:
      context &&
      output &&
      Number.isSafeInteger(context) &&
      Number.isSafeInteger(output) &&
      context > 0 &&
      output > 0
        ? { context, output: Math.min(output, context) }
        : undefined,
    cost: cost(row),
    tool_call:
      params?.some((p) => p === "tools" || p === "tool_choice") || undefined,
    temperature: params?.includes("temperature") || undefined,
    reasoning:
      levels.length > 0 ||
      reasoning?.default_enabled === true ||
      params?.includes("reasoning"),
    attachment: input?.some((value) => value !== "text"),
    modalities: input && out ? { input, output: out } : undefined,
    // An absent variants map lets OpenCode invent unsupported effort levels.
    variants: Object.fromEntries(
      levels.map((level) => [level, { reasoningEffort: level }]),
    ),
  }
}

export type OpenCodeSummary = {
  model: string
  name: string
  baseURL: string
  metadata: ReturnType<typeof metadata>
}

export function openCodeConfig(
  baseURL: string,
  catalog: readonly ModelObject[],
  preferred: readonly string[],
  version: 1 | 2 = 2,
) {
  if (/[{}]/.test(baseURL)) return
  const selectedIds = new Set(preferred)
  const rows = new Map<string, Pick<OpenCodeSummary, "name" | "metadata">>()
  for (const row of catalog) {
    if (!isChatModel(row) || !selectedIds.has(row.id)) continue
    rows.set(row.id, {
      name: typeof row.name === "string" ? row.name.trim() : "",
      metadata: metadata(row),
    })
  }
  const ids = [...selectedIds].filter((id) => rows.has(id))
  const model = ids[0]
  const selected = model ? rows.get(model) : undefined
  if (!model || !selected) return
  const models = Object.fromEntries(
    ids.map((id) => {
      const entry = rows.get(id)?.metadata
      if (version === 2 || !entry?.reasoning) return [id, entry]
      // OpenCode 1 merges built-in levels into the supplied variants.
      const variants = Object.fromEntries(
        efforts.map((level) => [
          level,
          entry.variants[level] ?? { disabled: true },
        ]),
      )
      return [id, { ...entry, variants }]
    }),
  )
  const otari = {
    npm: "@ai-sdk/openai-compatible",
    name: "Otari",
    options: { baseURL, apiKey: "{env:OTARI_API_KEY}" },
    models,
  }
  return {
    model,
    code: JSON.stringify({ provider: { otari } }, null, 2),
    summary: { model, baseURL, ...selected },
  }
}
