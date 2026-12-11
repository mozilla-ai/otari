// The replacement keys as a `.env` file: the base URL and the key an app reads,
// in the variables the code snippets read, then one variable per key, named for
// it.

import {
  OTARI_BASE_URL_ENV_VAR,
  SNIPPET_KEY_ENV_VAR,
} from "@/shared/helpers/requestSnippets"
import { oneLine } from "./planFormat"

interface EnvKey {
  name: string
  secret: string
  /** The key `OTARI_API_KEY` holds; the first key when none is. */
  isPrimary?: boolean
}

export const ENV_FILE_NAME = "otari-keys.env"

/** `prod-backend` → `OTARI_KEY_PROD_BACKEND`. */
export function envVariableName(name: string): string {
  const stem = name
    .toUpperCase()
    .replace(/[^A-Z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
  return `OTARI_KEY_${stem || "KEY"}`
}

/**
 * The file's text. Two keys whose names normalize alike get `_2`, `_3` and so
 * on, in the order given, so no secret overwrites another.
 */
export function buildEnvFile(keys: readonly EnvKey[], baseUrl: string): string {
  const used = new Set<string>()
  const lines = [
    "# Otari keys, created by the OpenRouter import. Plaintext secrets: keep this file out of git.",
    `${OTARI_BASE_URL_ENV_VAR}=${baseUrl}`,
  ]
  const primary = keys.find((key) => key.isPrimary) ?? keys.at(0)
  if (primary) {
    lines.push(
      `# The key your app reads: ${oneLine(primary.name)}.`,
      `${SNIPPET_KEY_ENV_VAR}=${primary.secret}`,
    )
  }
  for (const key of keys) {
    const stem = envVariableName(key.name)
    let name = stem
    for (let suffix = 2; used.has(name); suffix += 1) name = `${stem}_${suffix}`
    used.add(name)
    lines.push(`${name}=${key.secret}`)
  }
  return `${lines.join("\n")}\n`
}
