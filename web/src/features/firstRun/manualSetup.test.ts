import { expect, it } from "vitest"
import { pickCodingModels } from "./codingModels"
import { buildToolSetup } from "./codingToolSetup"
import { openCodeConfig } from "./openCode"

it("uses every coding model in all five manual setup tabs", () => {
  const catalog = Array.from({ length: 80 }, (_, i) => ({
    id: i === 0 ? "other/chat" : `vendor/coder-${i}`,
    type: "chat" as const,
    object: "model",
    created: 0,
    owned_by: "vendor",
    deployment_managed: true,
    pricing_source: "none",
    supported_parameters: ["tools"],
  }))
  const picks = pickCodingModels(catalog)
  const first = "vendor/coder-1"
  expect(picks).toHaveLength(79)
  expect(picks[0]).toBe(first)
  const baseUrl = "https://gateway.example"
  const setup = buildToolSetup({
    baseUrl,
    apiKey: "example-key",
    models: [first, ...picks.slice(1)],
    openCode: openCodeConfig(`${baseUrl}/api/v1`, catalog, picks),
  })
  const claude = JSON.parse(setup["claude-code"][0]?.code ?? "")
  expect(
    claude.modelPicker.options.map((option: { model: string }) => option.model),
  ).toEqual(picks)
  const opencode = JSON.parse(setup.opencode[0]?.code ?? "")
  expect(Object.keys(opencode.provider.otari.models)).toEqual(picks)
  expect(setup.codex[0]?.code).toContain(`model = "${first}"`)
  for (const tool of [setup.pi, setup.hermes]) {
    expect(tool[0]?.code?.replaceAll("\\\n", "")).toContain(
      `OTARI_MODELS="${picks.join(",")}"`,
    )
  }
})
