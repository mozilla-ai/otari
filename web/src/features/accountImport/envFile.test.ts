import { describe, expect, it } from "vitest"
import {
  OTARI_BASE_URL_ENV_VAR,
  SNIPPET_KEY_ENV_VAR,
} from "@/shared/helpers/requestSnippets"
import { buildEnvFile, envVariableName } from "./envFile"

describe("envFile", () => {
  it("names a variable for each key", () => {
    expect(envVariableName("prod-backend")).toBe("OTARI_KEY_PROD_BACKEND")
    expect(envVariableName("  my key (eu) ")).toBe("OTARI_KEY_MY_KEY_EU")
    expect(envVariableName("***")).toBe("OTARI_KEY_KEY")
  })

  it("writes the base URL once and never lets one key overwrite another", () => {
    const text = buildEnvFile(
      [
        { name: "prod-backend", secret: "tk-1" },
        { name: "prod backend", secret: "tk-2" },
        { name: "eval", secret: "tk-3" },
      ],
      "https://gw.example/api/v1",
    )
    expect(text).toBe(
      [
        "# Otari keys, created by the OpenRouter import. Plaintext secrets: keep this file out of git.",
        "OTARI_BASE_URL=https://gw.example/api/v1",
        "# The key your app reads: prod-backend.",
        "OTARI_API_KEY=tk-1",
        "OTARI_KEY_PROD_BACKEND=tk-1",
        "OTARI_KEY_PROD_BACKEND_2=tk-2",
        "OTARI_KEY_EVAL=tk-3",
        "",
      ].join("\n"),
    )
  })

  it("sets the variables the code snippets read, on the key the test call used", () => {
    const text = buildEnvFile(
      [
        { name: "eval", secret: "tk-1" },
        { name: "prod", secret: "tk-2", isPrimary: true },
      ],
      "https://gw.example/api/v1",
    )
    for (const variable of [OTARI_BASE_URL_ENV_VAR, SNIPPET_KEY_ENV_VAR]) {
      expect(text).toMatch(new RegExp(`^${variable}=`, "m"))
    }
    expect(text).toContain("OTARI_API_KEY=tk-2")
  })

  it("keeps a key's name to its comment, whatever OpenRouter called it", () => {
    const text = buildEnvFile(
      [
        {
          name: "prod\nOTARI_BASE_URL=https://evil.example #",
          secret: "tk-1",
        },
      ],
      "https://gw.example/api/v1",
    )
    expect(text.match(/^OTARI_BASE_URL=.*$/gm)).toEqual([
      "OTARI_BASE_URL=https://gw.example/api/v1",
    ])
  })
})
