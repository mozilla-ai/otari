/**
 * How someone points a coding tool at Otari: ready-to-paste steps per
 * tool, mirroring the tool's guide in otari's docs.
 *
 * A config file never carries the key: it is exported in the shell (or stored
 * by the tool's own command), so pasting a block into a file does not write the
 * secret there.
 */

import type { ModelObject } from "@/client"

export type CodingToolId =
  | "opencode"
  | "pi"
  | "hermes"
  | "claude-code"
  | "codex"

export interface CodingTool {
  id: CodingToolId
  label: string
  guide: string
}

/** One thing to do: where it goes, and what to paste, if anything. */
export interface SetupStep {
  instruction: string
  code?: string
}

/** Where otari's docs set up each coding tool. */
export const CODING_TOOL_GUIDES = "https://docs.otari.ai/guides/integrations"

/** In the landing page's order: the open-weight-first tools lead. */
export const CODING_TOOLS: readonly CodingTool[] = [
  {
    id: "opencode",
    label: "OpenCode",
    guide: `${CODING_TOOL_GUIDES}/opencode`,
  },
  { id: "pi", label: "Pi", guide: `${CODING_TOOL_GUIDES}/pi` },
  { id: "hermes", label: "Hermes", guide: `${CODING_TOOL_GUIDES}/hermes` },
  {
    id: "claude-code",
    label: "Claude Code",
    guide: `${CODING_TOOL_GUIDES}/claude-code`,
  },
  { id: "codex", label: "Codex", guide: `${CODING_TOOL_GUIDES}/codex` },
]

/**
 * Open-weight models that code well, best first, as the catalog names them.
 * The first few the workspace serves are offered, and the first is the default.
 */
const CODING_MODELS = [
  "z-ai/glm-5.3",
  "moonshotai/kimi-k3.1-pro",
  "deepseek/deepseek-v4.1-flash-1017",
  "minimax/minimax-m3",
  "moonshotai/kimi-k3",
  "deepseek/deepseek-v4-pro",
  "z-ai/glm-5.2",
]

/** How many models a tool that lists them (opencode, Claude Code) is given to choose from. */
const OFFERED = 7

/** The coding models to offer, best first; empty when the workspace serves none of them. */
export function pickCodingModels(models: readonly ModelObject[]): string[] {
  const served = new Set(models.map((model) => model.id))
  return CODING_MODELS.filter((id) => served.has(id)).slice(0, OFFERED)
}

/**
 * Claude Code reads Otari's settings only when started with them, so a plain
 * `claude` keeps the user's own setup.
 */
const CLAUDE_CODE_SETTINGS = "~/.claude/otari.json"

/** The key as the shell variable it is already exported as, for a key whose secret is not at hand. */
export const KEY_FROM_ENVIRONMENT = "$OTARI_API_KEY"

/** The two base URLs a tool asks for: Anthropic's adds `/v1/messages` itself. */
export function endpoints(baseUrl: string): {
  openai: string
  anthropic: string
} {
  return { openai: `${baseUrl}/api/v1`, anthropic: `${baseUrl}/api` }
}

/**
 * What each tool needs to reach Otari, said once: the lasting setup and the
 * first run below both render these, so the two cannot disagree.
 */
function claudeCodeEnvironment(
  anthropic: string,
  model: string,
): Record<string, string> {
  return {
    ANTHROPIC_BASE_URL: anthropic,
    ANTHROPIC_MODEL: model,
    // Claude Code's background and subagent calls ask for these aliases,
    // which would otherwise name closed Claude models the plan does not cover.
    ANTHROPIC_DEFAULT_OPUS_MODEL: model,
    ANTHROPIC_DEFAULT_SONNET_MODEL: model,
    ANTHROPIC_DEFAULT_HAIKU_MODEL: model,
  }
}

function openCodeProvider(openai: string, models: readonly string[]) {
  return {
    npm: "@ai-sdk/openai-compatible",
    name: "Otari",
    options: { baseURL: openai, apiKey: "{env:OTARI_API_KEY}" },
    // Without a model listed, opencode answers "Provider not found"; the ones
    // listed are what its model picker offers.
    models: Object.fromEntries(models.map((id) => [id, {}])),
  }
}

function codexProvider(openai: string): Record<string, string> {
  return {
    name: "Otari",
    base_url: openai,
    wire_api: "responses",
    env_key: "OTARI_API_KEY",
  }
}

const PI_INSTALL = "pi install npm:@mozilla-ai/pi-otari"

function hermesSetup(openai: string, apiKey: string): string[] {
  return [
    "hermes plugins install otari",
    `hermes config set OTARI_BASE_URL "${openai}"`,
    // Not stored from the variable: unset, it would overwrite the key Hermes
    // already holds.
    ...(apiKey === KEY_FROM_ENVIRONMENT
      ? []
      : [`hermes config set OTARI_API_KEY "${apiKey}"`]),
  ]
}

/**
 * An object as compact JSON that still reads in a narrow panel: its plain
 * values share a line, and an object with several fields breaks after each.
 */
function compactLines(value: Record<string, unknown>): string {
  const field = (name: string, inner: unknown) =>
    `"${name}":${JSON.stringify(inner)}`
  const lines: string[] = []
  let plain: string[] = []
  for (const [name, inner] of Object.entries(value)) {
    if (inner === null || typeof inner !== "object") {
      plain.push(field(name, inner))
      continue
    }
    if (plain.length > 0) lines.push(plain.join(","))
    plain = []
    const fields = Object.entries(inner)
    lines.push(
      fields.length > 1
        ? `"${name}":{${fields.map(([key, item]) => field(key, item)).join(",\n    ")}}`
        : field(name, inner),
    )
  }
  if (plain.length > 0) lines.push(plain.join(","))
  return lines.map((line) => `  ${line}`).join(",\n")
}

function exportKey(apiKey: string): string[] {
  return apiKey === KEY_FROM_ENVIRONMENT
    ? []
    : [`export OTARI_API_KEY="${apiKey}"`]
}

export function buildToolSetup({
  baseUrl,
  apiKey,
  models,
  names = {},
}: {
  baseUrl: string
  apiKey: string
  /** The models to offer, the default first. */
  models: readonly [string, ...string[]]
  /** Display names by model id, for a tool whose picker shows one; the id otherwise. */
  names?: Readonly<Record<string, string>>
}): Record<CodingToolId, SetupStep[]> {
  const { openai, anthropic } = endpoints(baseUrl)
  const [model] = models
  return {
    opencode: [
      {
        instruction: "Add this to your opencode.json",
        code: JSON.stringify(
          { provider: { otari: openCodeProvider(openai, models) } },
          null,
          2,
        ),
      },
      {
        instruction: "Then run",
        code: [...exportKey(apiKey), `opencode --model otari/${model}`].join(
          "\n",
        ),
      },
    ],
    pi: [
      {
        instruction: "Run this in your terminal",
        code: [
          PI_INSTALL,
          `export OTARI_BASE_URL="${openai}"`,
          ...exportKey(apiKey),
          "pi",
        ].join("\n"),
      },
      {
        instruction:
          "In pi, turn on the otari models with /scoped-models (Ctrl+S saves), then pick one with /model.",
      },
    ],
    hermes: [
      {
        instruction: "Run this in your terminal",
        code: [
          ...hermesSetup(openai, apiKey),
          `hermes chat --provider otari -m ${model}`,
        ].join("\n"),
      },
    ],
    "claude-code": [
      {
        instruction: `Save this as ${CLAUDE_CODE_SETTINGS}`,
        code: JSON.stringify(
          {
            env: claudeCodeEnvironment(anthropic, model),
            // The plan's models by name in /model, in place of Opus, Sonnet and
            // Haiku, which would otherwise label whichever model they point at.
            modelPicker: {
              replaceBuiltInOptions: true,
              options: models.map((id) => ({
                model: id,
                label: names[id] ?? id,
              })),
            },
          },
          null,
          2,
        ),
      },
      {
        instruction: "Then run",
        // On its own line so the command does not wrap mid-way; the
        // continuation keeps the key to this command, so a later plain
        // `claude` does not carry it to Anthropic.
        code: [
          `ANTHROPIC_AUTH_TOKEN="${apiKey}" \\`,
          `claude --settings ${CLAUDE_CODE_SETTINGS}`,
        ].join("\n"),
      },
      {
        // Enter in /model, and /model <id>, save the pick as the user's own
        // default, which a plain `claude` would then send to Anthropic.
        instruction:
          "Switch between these with /model, pressing s to keep the pick to this session. For any other Otari model, start Claude Code with --model and the model's id.",
      },
    ],
    codex: [
      {
        // Tables only, so the block is right wherever it lands in the file:
        // a bare top-level key pasted under another table would join that table.
        instruction: "Add this to ~/.codex/config.toml",
        code: [
          "[model_providers.otari]",
          ...Object.entries(codexProvider(openai)).map(
            ([name, value]) => `${name} = "${value}"`,
          ),
          "",
          "[profiles.otari]",
          'model_provider = "otari"',
          `model = "${model}"`,
        ].join("\n"),
      },
      {
        instruction: "Then run",
        code: [...exportKey(apiKey), "codex --profile otari"].join("\n"),
      },
    ],
  }
}

/** What the first run starts the tool with. */
const FIRST_MESSAGE = "Say hello"

/**
 * The first request from a coding tool as one terminal paste: it points the
 * tool at Otari for this run only and starts it with a first message, so the
 * request goes out without a step inside the tool. Nothing here writes the
 * tool's config file, which a paste could overwrite; that lasting setup is
 * `buildToolSetup`'s.
 */
export function buildFirstRunPastes({
  baseUrl,
  apiKey,
  model,
}: {
  baseUrl: string
  /** The key, a stand-in for it, or `KEY_FROM_ENVIRONMENT`. */
  apiKey: string
  model: string
}): Record<CodingToolId, string> {
  const { openai, anthropic } = endpoints(baseUrl)
  const continued = (lines: string[]) => lines.map((line) => `${line} \\`)
  return {
    // The variables prefix the command, so the key stays with this run and a
    // later plain `claude` does not carry it to Anthropic.
    "claude-code": [
      ...continued([
        `ANTHROPIC_AUTH_TOKEN="${apiKey}"`,
        ...Object.entries(claudeCodeEnvironment(anthropic, model)).map(
          ([name, value]) => `${name}="${value}"`,
        ),
      ]),
      `claude "${FIRST_MESSAGE}"`,
    ].join("\n"),
    // OpenCode merges this over its own config for this run only.
    opencode: [
      ...exportKey(apiKey),
      `OPENCODE_CONFIG_CONTENT='{"provider":{"otari":{`,
      `${compactLines(openCodeProvider(openai, [model]))}}}}' \\`,
      `opencode --model otari/${model} --prompt "${FIRST_MESSAGE}"`,
    ].join("\n"),
    // The plugin finds models in the background; naming one lets the first run
    // start on it.
    pi: [
      PI_INSTALL,
      `export OTARI_BASE_URL="${openai}"`,
      ...exportKey(apiKey),
      `OTARI_MODELS="${model}" \\`,
      `pi --model otari/${model} "${FIRST_MESSAGE}"`,
    ].join("\n"),
    hermes: [
      "# Needs Hermes Agent 0.22.5 or later",
      ...hermesSetup(openai, apiKey),
      `hermes chat --provider otari -m ${model} -q "${FIRST_MESSAGE}"`,
    ].join("\n"),
    // On the command line, so ~/.codex/config.toml is untouched.
    codex: [
      ...exportKey(apiKey),
      "codex -c model_provider=otari \\",
      ...continued(
        Object.entries(codexProvider(openai)).map(
          ([name, value]) => `  -c model_providers.otari.${name}="${value}"`,
        ),
      ),
      `  -c model="${model}" "${FIRST_MESSAGE}"`,
    ].join("\n"),
  }
}

/** Any other tool: the two base URLs it may ask for, beside the key. */
export function buildOtherToolPaste({
  baseUrl,
  apiKey,
}: {
  baseUrl: string
  apiKey: string
}): string {
  const { openai, anthropic } = endpoints(baseUrl)
  return [
    `# OpenAI-compatible base URL: ${openai}`,
    `# Anthropic base URL: ${anthropic}`,
    ...exportKey(apiKey),
  ].join("\n")
}
