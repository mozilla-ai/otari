import { expect, it } from "vitest"
import type { ModelObject } from "@/client"
import { pickCodingModels } from "./codingModels"

const row = (id: string): ModelObject => ({
  id,
  object: "model",
  created: 0,
  owned_by: "vendor",
  deployment_managed: true,
  pricing_source: "none",
  supported_parameters: ["tools"],
})

it("keeps all coding releases and variants in catalog order", () => {
  const ids = [
    "z-ai/glm-5.3",
    "moonshotai/kimi-k3",
    "minimax/minimax-m3.1-flash",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "deepseek/deepseek-v4.1-flash-1214-us",
    "provider:Qwen3-Coder-30B",
    "qwen/qwen3-coder:free",
    "vendor:glm-5:fast",
    "qwen3-coder:480b",
    "mistral/devstral-2",
    "codestral-latest",
    "seed-2.0-code",
    "openai/gpt-5-codex",
  ]
  expect(pickCodingModels([...ids.map(row), row("z-ai/glm-5.3")])).toEqual(ids)
})

it("never substitutes a generic chat model or unsafe ID for an empty coding catalog", () => {
  expect(
    pickCodingModels([
      ...[
        "v/chat",
        "code/normal",
        "decoder",
        "glm-50",
        "deepseek-v40",
        "--coder",
        "coder-{file:secret}",
        "coder;bad",
      ].map(row),
      { ...row("vendor/coder"), type: "embedding" },
      { ...row("code-1"), private_only: true },
    ]),
  ).toEqual([])
})
