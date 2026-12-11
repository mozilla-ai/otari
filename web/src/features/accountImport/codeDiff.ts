// What an app changes to move from OpenRouter to Otari, as a diff per language.
//
// Two values always change, the base URL and the key, and every snippet reads
// both from the variables the downloaded `.env` file sets. The model changes
// only when the id the test call sent differs from the OpenRouter id an app
// would already be sending, which is why that id is the input: the diff never
// promises a model id nothing has called, and has no model line when no call
// passed. curl is the exception: a request with no body is not a request, so it
// always sends one, with the model the keys should reach or a placeholder.

import {
  literal,
  OTARI_BASE_URL_ENV_VAR,
  SNIPPET_KEY_ENV_VAR,
  shellSingleQuoted,
} from "@/shared/helpers/requestSnippets"
import { oneLine } from "./planFormat"

const OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
const OPENROUTER_KEY_ENV_VAR = "OPENROUTER_API_KEY"
/** What the curl body names when no model is known: plainly a value to fill in. */
export const MODEL_PLACEHOLDER = "YOUR_MODEL_ID"

type DiffLineKind = "added" | "removed" | "context"

export interface DiffLine {
  kind: DiffLineKind
  text: string
}

export type CodeDiffTab = "python" | "typescript" | "env" | "curl" | "agent"

export const CODE_DIFF_TABS: readonly { id: CodeDiffTab; label: string }[] = [
  { id: "python", label: "Python" },
  { id: "typescript", label: "TypeScript" },
  { id: "env", label: ".env" },
  { id: "curl", label: "curl" },
  { id: "agent", label: "Coding agent prompt" },
]

/**
 * The OpenRouter id an app sends for the model Otari's test call used:
 * `openrouter:openai/gpt-4o-mini` and `openai:gpt-4o-mini` were both
 * `openai/gpt-4o-mini` there.
 */
export function openRouterModelId(otariModel: string): string {
  if (otariModel.startsWith("openrouter:"))
    return otariModel.slice("openrouter:".length)
  const colon = otariModel.indexOf(":")
  if (colon > 0 && !otariModel.includes("/"))
    return `${otariModel.slice(0, colon)}/${otariModel.slice(colon + 1)}`
  return otariModel
}

const context = (text: string): DiffLine => ({ kind: "context", text })
const added = (text: string): DiffLine => ({ kind: "added", text })
const removed = (text: string): DiffLine => ({ kind: "removed", text })

/** `before` → `after` when they differ, else the one line as context. */
function change(before: string, after: string): DiffLine[] {
  return before === after ? [context(after)] : [removed(before), added(after)]
}

interface CodeDiffInput {
  /** Otari's OpenAI-compatible base URL, `/api/v1` included. */
  baseUrl: string
  /** The model id the test call sent and saw pass, or `""` when none did. */
  model: string
  /**
   * A model the keys should reach that no call has passed with yet, or `""`.
   * Only the curl body reads it, unchanged on both sides.
   */
  untestedModel?: string
}

export function buildCodeDiff(
  tab: Exclude<CodeDiffTab, "agent">,
  { baseUrl, ...ids }: CodeDiffInput,
): DiffLine[] {
  const model = oneLine(ids.model)
  const untestedModel = oneLine(ids.untestedModel ?? "")
  const before = openRouterModelId(model)
  const hasModel = model !== ""
  switch (tab) {
    case "python":
      return [
        context("import os"),
        context("from openai import OpenAI"),
        context(""),
        context("client = OpenAI("),
        removed(`    base_url=${literal(OPENROUTER_BASE_URL)},`),
        removed(`    api_key=os.environ[${literal(OPENROUTER_KEY_ENV_VAR)}],`),
        added(`    base_url=os.environ[${literal(OTARI_BASE_URL_ENV_VAR)}],`),
        added(`    api_key=os.environ[${literal(SNIPPET_KEY_ENV_VAR)}],`),
        context(")"),
        ...(hasModel
          ? [
              context("resp = client.chat.completions.create("),
              ...change(
                `    model=${literal(before)},`,
                `    model=${literal(model)},`,
              ),
              context('    messages=[{"role": "user", "content": "Hello"}],'),
              context(")"),
            ]
          : []),
      ]
    case "typescript":
      return [
        context('import OpenAI from "openai"'),
        context(""),
        context("const client = new OpenAI({"),
        removed(`  baseURL: ${literal(OPENROUTER_BASE_URL)},`),
        removed(`  apiKey: process.env.${OPENROUTER_KEY_ENV_VAR},`),
        added(`  baseURL: process.env.${OTARI_BASE_URL_ENV_VAR},`),
        added(`  apiKey: process.env.${SNIPPET_KEY_ENV_VAR},`),
        context("})"),
        ...(hasModel
          ? [
              context("const resp = await client.chat.completions.create({"),
              ...change(
                `  model: ${literal(before)},`,
                `  model: ${literal(model)},`,
              ),
              context('  messages: [{ role: "user", content: "Hello" }],'),
              context("})"),
            ]
          : []),
      ]
    case "env":
      return [
        removed(`${OPENROUTER_KEY_ENV_VAR}=sk-or-v1-…`),
        added(`${OTARI_BASE_URL_ENV_VAR}=${baseUrl}`),
        added(`${SNIPPET_KEY_ENV_VAR}=<from otari-keys.env>`),
      ]
    case "curl": {
      const body = (id: string) =>
        `  -d ${shellSingleQuoted(`{"model": ${literal(id)}, "messages": [{"role": "user", "content": "Hello"}]}`)}`
      return [
        context("curl \\"),
        removed(`  ${OPENROUTER_BASE_URL}/chat/completions \\`),
        removed(`  -H "Authorization: Bearer $${OPENROUTER_KEY_ENV_VAR}" \\`),
        added(`  "$${OTARI_BASE_URL_ENV_VAR}/chat/completions" \\`),
        added(`  -H "Authorization: Bearer $${SNIPPET_KEY_ENV_VAR}" \\`),
        ...(hasModel
          ? [
              context('  -H "Content-Type: application/json" \\'),
              ...change(body(before), body(model)),
            ]
          : [
              context('  -H "Content-Type: application/json" \\'),
              context(body(untestedModel || MODEL_PLACEHOLDER)),
            ]),
      ]
    }
  }
}

/** A diff as the text a copy yields: the file after the change. */
export function diffResult(lines: readonly DiffLine[]): string {
  return lines
    .filter((line) => line.kind !== "removed")
    .map((line) => line.text)
    .join("\n")
}

/** A prompt for a coding agent that makes the same change in a codebase. */
export function buildMigrationPrompt({
  baseUrl,
  ...ids
}: CodeDiffInput): string {
  const model = oneLine(ids.model)
  const before = openRouterModelId(model)
  // As code, so an id reads as a name and never as an instruction. The fence outruns every backtick run
  // inside, so the id cannot close it early and keeps every character.
  const code = (id: string) => {
    const runs = Array.from(id.matchAll(/`+/g), (run) => run[0].length)
    const fence = "`".repeat(Math.max(0, ...runs) + 1)
    const pad = /^`|`$/.test(id) ? " " : ""
    return `${fence}${pad}${id}${pad}${fence}`
  }
  return [
    "Switch this project from OpenRouter to Otari.",
    `1. Wherever an OpenAI-compatible client is created, read the base URL from ${OTARI_BASE_URL_ENV_VAR} (set to ${baseUrl}) instead of using ${OPENROUTER_BASE_URL}.`,
    `2. Replace ${OPENROUTER_KEY_ENV_VAR} with ${SNIPPET_KEY_ENV_VAR} in code, env templates and deploy config. Never commit the key value.`,
    model === ""
      ? "3. Keep model names as they are, and list every one you find so I can check that Otari serves it."
      : before === model
        ? `3. Keep model names as they are. ${code(model)} was tested through Otari under the same name.`
        : `3. Replace the model name ${code(before)} with ${code(model)}.`,
    "4. Do not change anything else. Show me the diff before you finish.",
  ].join("\n")
}
