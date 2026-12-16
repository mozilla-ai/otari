import { describe, expect, it } from "vitest"

import type { HostedModel, ModelObject, OrganizationContext } from "@/client"
import { minutesLeft } from "./ApproveStep"
import { buildCliSetupCommand, buildCliSetupPrompt } from "./agentPrompt"
import { lanesOf, modelLabel } from "./ConnectedStep"
import { pickFirstModel } from "./firstModel"
import { canMakeKeys, isGuidePath } from "./offer"

const model = (id: string, overrides: Partial<ModelObject> = {}) =>
  ({
    id,
    object: "model",
    created: 0,
    owned_by: "openai",
    deployment_managed: false,
    pricing_source: "none",
    ...overrides,
  }) as ModelObject

const hosted = (
  name: string,
  vendor: string | null,
  enabled = true,
): HostedModel => ({ model: name, vendor, enabled }) as HostedModel

describe("pickFirstModel", () => {
  it("names the first chat model the gateway lists", () => {
    expect(
      pickFirstModel([
        model("openai/text-embedding-3", { type: "embedding" }),
        model("openai/gpt-4o-mini", { name: "GPT-4o mini" }),
        model("openai/gpt-4o"),
      ]),
    ).toEqual({ id: "openai/gpt-4o-mini", name: "GPT-4o mini" })
  })

  it("falls back to the first model of any kind, and to none for an empty list", () => {
    expect(pickFirstModel([model("a/embed", { type: "embedding" })])?.id).toBe(
      "a/embed",
    )
    expect(pickFirstModel([])).toBeUndefined()
  })
})

describe("lanesOf", () => {
  it("groups served models by vendor, the largest first, and leaves out withheld ones", () => {
    const lanes = lanesOf([
      hosted("b", "Alibaba"),
      hosted("a", "Alibaba"),
      hosted("c", "DeepSeek"),
      hosted("d", "Moonshot AI", false),
      hosted("e", null),
    ])

    expect(lanes).toEqual([
      { vendor: "Alibaba", models: ["a", "b"], count: 2 },
      { vendor: "DeepSeek", models: ["c"], count: 1 },
      { vendor: "Other", models: ["e"], count: 1 },
    ])
  })

  it("is empty for no models", () => {
    expect(lanesOf([])).toEqual([])
  })
})

describe("modelLabel", () => {
  it("drops the vendor in front of a model, and only that", () => {
    expect(modelLabel("alibaba/qwen3-30b-a3b")).toBe("qwen3-30b-a3b")
    expect(modelLabel("meta/llama/3.1-8b")).toBe("llama/3.1-8b")
    expect(modelLabel("deepseek-v3.1")).toBe("deepseek-v3.1")
  })
})

describe("minutesLeft", () => {
  it.each([
    [900, "15 min left"],
    [61, "2 min left"],
    [60, "1 min left"],
    [1, "1 min left"],
    [0, "Expiring"],
    [undefined, undefined],
  ])("reads %s seconds as %s", (seconds, expected) => {
    expect(minutesLeft(seconds)).toBe(expected)
  })
})

describe("isGuidePath", () => {
  it.each([
    ["/", true],
    ["/traces", true],
    ["/traces/abc", true],
    ["/requests", true],
    ["/keys", false],
    ["/tracesfoo", false],
    ["/organization/usage", false],
  ])("%s is %s", (path, expected) => {
    expect(isGuidePath(path)).toBe(expected)
  })
})

describe("canMakeKeys", () => {
  const context = (role: string) => ({ role }) as OrganizationContext

  it("is for anyone who is not a viewer of the organization or the workspace", () => {
    expect(canMakeKeys(context("member"), "member")).toBe(true)
    expect(canMakeKeys(context("viewer"), "member")).toBe(false)
    expect(canMakeKeys(context("member"), "viewer")).toBe(false)
    expect(canMakeKeys(context("member"), undefined)).toBe(false)
    expect(canMakeKeys(undefined, "member")).toBe(false)
  })

  it.each(["owner", "admin"])(
    "leaves out an organization %s in a workspace they are not a member of",
    (role) => {
      expect(canMakeKeys(context(role), undefined)).toBe(false)
    },
  )
})

describe("the otari setup command and prompt", () => {
  it("names the deployment, so an EU account reaches its own region", () => {
    expect(buildCliSetupCommand("https://eu.api.otari.ai")).toBe(
      "brew install mozilla-ai/tap/otari && otari setup --url https://eu.api.otari.ai",
    )
    expect(buildCliSetupPrompt("https://eu.api.otari.ai")).toBe(
      "Set me up on Otari: install the otari CLI with brew, run `otari setup --url https://eu.api.otari.ai`, and wait while I approve in the browser.",
    )
  })

  it("names a self-hosted gateway", () => {
    expect(buildCliSetupCommand("https://gw.example.com")).toBe(
      "brew install mozilla-ai/tap/otari && otari setup --url https://gw.example.com",
    )
    expect(buildCliSetupPrompt("https://gw.example.com")).toContain(
      "`otari setup --url https://gw.example.com`",
    )
  })
})
