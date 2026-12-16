/**
 * How a new subscriber points a coding tool at Otari: ready-to-paste steps per
 * tool, mirroring the tool's guide in otari's docs.
 *
 * A config file never carries the key: it is exported in the shell (or stored
 * by the tool's own command), so pasting a block into a file does not write the
 * secret there.
 */

import type { openCodeConfig } from "./openCode"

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
 * The version a tool's setup needs, said beside the setup on the onboarding
 * step. Older versions of Hermes Agent refuse the plugin's install.
 */
export const TOOL_REQUIREMENTS: Partial<Record<CodingToolId, string>> = {
  hermes: "Needs Hermes Agent 0.22.5 or later.",
}

/**
 * Claude Code reads Otari's settings only when started with them, so a plain
 * `claude` keeps the user's own setup.
 */
const CLAUDE_CODE_SETTINGS = "~/.claude/otari.json"

/** Where `codex --profile otari` reads the profile from. */
const CODEX_PROFILE = "~/.codex/otari.config.toml"

/** The key as the shell variable it is already exported as, for a key whose secret is not at hand. */
export const KEY_FROM_ENVIRONMENT = "$OTARI_API_KEY"

/** The two base URLs a tool asks for: Anthropic's adds `/v1/messages` itself. */
export function endpoints(baseUrl: string): {
  openai: string
  anthropic: string
} {
  return { openai: `${baseUrl}/api/v1`, anthropic: `${baseUrl}/api` }
}

export function buildToolSetup({
  baseUrl,
  apiKey,
  models,
  openCode,
  names = {},
}: {
  baseUrl: string
  apiKey: string
  /** The models to offer, the default first. */
  models: readonly [string, ...string[]]
  openCode: ReturnType<typeof openCodeConfig>
  /** Display names by model id, for a tool whose picker shows one; the id otherwise. */
  names?: Readonly<Record<string, string>>
}): Record<CodingToolId, SetupStep[]> {
  const { openai, anthropic } = endpoints(baseUrl)
  const [model] = models
  // Shell continuations let the panel fold long lists without changing the value.
  const modelList = models.join(",\\\n")
  const isFromEnvironment = apiKey === KEY_FROM_ENVIRONMENT
  const exportKey = isFromEnvironment
    ? []
    : [`export OTARI_API_KEY="${apiKey}"`]
  // Not stored from the variable: unset, it would overwrite the key Hermes
  // already holds.
  const storeKey = isFromEnvironment
    ? []
    : [`hermes config set OTARI_API_KEY "${apiKey}"`]
  return {
    opencode: openCode
      ? [
          {
            instruction: "Add this to your opencode.json",
            code: openCode.code,
          },
          {
            instruction: "Then run (add --standalone on OpenCode 2)",
            code: [
              ...exportKey,
              `opencode --model otari/${openCode.model}`,
            ].join("\n"),
          },
          {
            instruction:
              "This copy includes the workspace’s coding models. Your key may allow fewer. For automatic updates, run otari setup once and launch with otari opencode.",
          },
        ]
      : [
          {
            instruction:
              "No chat models are available. Check the Models page for workspace access.",
          },
        ],
    pi: [
      {
        instruction: "Run this in your terminal",
        code: [
          "pi install npm:@mozilla-ai/pi-otari",
          `export OTARI_BASE_URL="${openai}"`,
          ...exportKey,
          `OTARI_MODELS_ONLY=1 OTARI_MODELS="${modelList}" pi`,
        ].join("\n"),
      },
      {
        instruction:
          "Pick a model with /model. Run otari setup once and launch with otari pi to refresh your coding models.",
      },
    ],
    hermes: [
      {
        instruction: "Run this in your terminal",
        code: [
          "hermes plugins install otari",
          `hermes config set OTARI_BASE_URL "${openai}"`,
          ...storeKey,
          `OTARI_MODELS="${modelList}" hermes chat --provider otari -m ${model}`,
        ].join("\n"),
      },
      {
        instruction:
          "This list reflects your workspace today. Use otari setup and otari hermes for automatic updates.",
      },
    ],
    "claude-code": [
      {
        instruction: `Save this as ${CLAUDE_CODE_SETTINGS}`,
        code: JSON.stringify(
          {
            env: {
              ANTHROPIC_BASE_URL: anthropic,
              ANTHROPIC_MODEL: model,
              // Claude Code's background and subagent calls ask for these aliases,
              // which would otherwise name closed Claude models the plan does not cover.
              ANTHROPIC_DEFAULT_OPUS_MODEL: model,
              ANTHROPIC_DEFAULT_SONNET_MODEL: model,
              ANTHROPIC_DEFAULT_HAIKU_MODEL: model,
            },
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
        // A file of its own, which `codex --profile otari` layers over the
        // user's config.toml: Codex 0.167 refuses a [profiles.otari] table.
        instruction: `Save this as ${CODEX_PROFILE}`,
        code: [
          'model_provider = "otari"',
          `model = "${model}"`,
          "",
          "[model_providers.otari]",
          'name = "Otari"',
          `base_url = "${openai}"`,
          'wire_api = "responses"',
          'env_key = "OTARI_API_KEY"',
        ].join("\n"),
      },
      {
        instruction: "Then run",
        code: [...exportKey, "codex --profile otari"].join("\n"),
      },
      {
        instruction:
          "This profile sets one starting model. Use otari setup and otari codex for a refreshed picker on supported versions.",
      },
    ],
  }
}
