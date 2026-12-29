/**
 * The first request as one paste for a terminal, in each language the send
 * step offers: the key exported, then the call. The agent prompt is the one
 * that is not a terminal paste (`agentPrompt.ts`).
 *
 * cURL is otari's snippet. The programs are fed to their interpreter through a
 * heredoc and use only what ships with it (`urllib`, `fetch`), so the paste
 * runs where it lands: an SDK would need an install first, and a Python that
 * follows PEP 668 refuses a global `pip install`.
 */

import { API_ROOT } from "@/shared/api/client"
import {
  buildCurlSnippet,
  DEFAULT_MESSAGE,
  literal,
  SNIPPET_KEY_ENV_VAR,
  SNIPPET_MODEL_PLACEHOLDER,
  shellSingleQuoted,
} from "@/shared/helpers/requestSnippets"
import { buildAgentPrompt } from "./agentPrompt"
import { KEY_FROM_ENVIRONMENT } from "./codingToolSetup"

export type CodeLanguage = "curl" | "agent-prompt" | "python" | "typescript"

/** The picker's order; cURL, the first, is the default. */
export const CODE_LANGUAGES: ReadonlyArray<{
  id: CodeLanguage
  label: string
}> = [
  { id: "curl", label: "cURL" },
  { id: "agent-prompt", label: "Agent prompt" },
  { id: "python", label: "Python" },
  { id: "typescript", label: "TypeScript" },
]

/** The export a paste opens with; none when the key is read from a variable already set. */
function exportKey(apiKey: string): string[] {
  if (apiKey === KEY_FROM_ENVIRONMENT) return []
  const value = /^[A-Za-z0-9_-]+$/.test(apiKey)
    ? apiKey
    : shellSingleQuoted(apiKey)
  return [`export ${SNIPPET_KEY_ENV_VAR}=${value}`]
}

export function buildFirstCommand({
  language,
  baseUrl,
  apiKey,
  model,
}: {
  language: CodeLanguage
  baseUrl: string
  /** The key itself, a stand-in for it, or `KEY_FROM_ENVIRONMENT`. */
  apiKey: string
  model?: string
}): string {
  if (language === "curl") {
    return buildCurlSnippet({ baseUrl, apiKey, model })
  }
  if (language === "agent-prompt") return buildAgentPrompt({ baseUrl, model })
  const url = literal(`${baseUrl}${API_ROOT}/chat/completions`)
  const body = `{"model": ${literal(model ?? SNIPPET_MODEL_PLACEHOLDER)}, "messages": [{"role": "user", "content": ${literal(DEFAULT_MESSAGE)}}]}`
  if (language === "python") {
    return [
      ...exportKey(apiKey),
      "python3 - <<'PY'",
      "import json, os, urllib.request",
      "",
      "request = urllib.request.Request(",
      `    ${url},`,
      `    data=json.dumps(${body}).encode(),`,
      `    headers={"Authorization": "Bearer " + os.environ["${SNIPPET_KEY_ENV_VAR}"], "Content-Type": "application/json"},`,
      ")",
      "with urllib.request.urlopen(request) as response:",
      '    print(json.load(response)["choices"][0]["message"]["content"])',
      "PY",
    ].join("\n")
  }
  // Plain enough to be TypeScript and JavaScript both, so Node runs it as is.
  return [
    ...exportKey(apiKey),
    "node --input-type=module <<'TS'",
    `const response = await fetch(${url}, {`,
    '  method: "POST",',
    "  headers: {",
    `    Authorization: \`Bearer \${process.env.${SNIPPET_KEY_ENV_VAR}}\`,`,
    '    "Content-Type": "application/json",',
    "  },",
    `  body: JSON.stringify(${body}),`,
    "})",
    "const reply = await response.json()",
    "console.log(reply.choices?.[0]?.message?.content ?? reply)",
    "TS",
  ].join("\n")
}
