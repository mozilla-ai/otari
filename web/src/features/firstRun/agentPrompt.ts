/**
 * The first request through someone's own coding agent, in their own project:
 * a line that sets the key, which they run or save themselves, and a prompt
 * that refers to the key only by its variable. A pasted key would travel to
 * the agent's model provider and stay in its transcript.
 *
 * The prompt is written to end on a live request: agents tend to stop after
 * editing files, or to answer a blocked network with a mock, and either leaves
 * the page listening. Its wording lives here alone, so it can change without
 * touching the page.
 */

import { API_ROOT } from "@/shared/api/client"
import {
  SNIPPET_KEY_ENV_VAR,
  SNIPPET_MODEL_PLACEHOLDER,
  shellSingleQuoted,
} from "@/shared/helpers/requestSnippets"

/**
 * The line that sets the key: runs in a shell, and reads as a line of a
 * `.env` file too (python-dotenv and Node's dotenv both take the `export`).
 */
export function buildKeyLine(apiKey: string): string {
  // The concealed stand-in's dots need no quoting either, so it reads as the line copied.
  const value = /^[A-Za-z0-9_•-]+$/.test(apiKey)
    ? apiKey
    : shellSingleQuoted(apiKey)
  return `export ${SNIPPET_KEY_ENV_VAR}=${value}`
}

/**
 * Five lines: what Otari is, where, which model, where the key is, and what
 * to do, ending on a live request and on network access, which agents often
 * sandbox (and then mock the call, which leaves the page listening).
 */
export function buildAgentPrompt({
  baseUrl,
  model = SNIPPET_MODEL_PLACEHOLDER,
}: {
  baseUrl: string
  model?: string
}): string {
  return [
    "Connect this project to Otari, an OpenAI-compatible gateway.",
    `Base URL: ${baseUrl}${API_ROOT}`,
    `Model: ${model}`,
    `API key: read it from ${SNIPPET_KEY_ENV_VAR}. Never print or commit it.`,
    "Point the project's OpenAI-compatible client at Otari, or add a small function if it has none. Then send one real request and print the reply. If network access is blocked, ask me to allow it.",
  ].join("\n")
}

/** Installs the `otari` CLI; `otari setup` follows it on the same line. */
export const CLI_INSTALL = "brew install mozilla-ai/tap/otari"

/** The one line that installs the CLI and connects this machine to this deployment and region. */
export function buildCliSetupCommand(baseUrl: string): string {
  return `${CLI_INSTALL} && otari setup --url ${baseUrl}`
}

/**
 * The same setup handed to a coding agent. It says who approves and never
 * mentions a key: the CLI stores its own, and the agent has no need to see it.
 */
export function buildCliSetupPrompt(baseUrl: string): string {
  return `Set me up on Otari: install the otari CLI with brew, run \`otari setup --url ${baseUrl}\`, and wait while I approve in the browser.`
}
