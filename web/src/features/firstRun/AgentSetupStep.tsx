import { useState } from "react"
import type { ModelObject } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import type { SetupFailure } from "@/features/onboarding/setupFailureCopy"
import { SNIPPET_MODEL_PLACEHOLDER } from "@/shared/helpers/requestSnippets"
import { CommandPanel } from "./CommandPanel"
import {
  buildFirstRunPastes,
  buildOtherToolPaste,
  CODING_TOOLS,
  type CodingToolId,
  pickCodingModels,
} from "./codingToolSetup"
import { pickFirstModel } from "./firstModel"
import { KeyLine } from "./KeyLine"
import { ListeningLine } from "./ListeningLine"
import { STILL_LISTENING_SECONDS, useElapsedSeconds } from "./listening"
import { QuietAction } from "./QuietAction"
import { type CommandKey, keyFor, SAVE_THE_KEY } from "./SendStep"
import { StepHead } from "./StepHead"

export type ToolChoice = CodingToolId | "other"

/** The picker's order: the default first, then the rest as the guides list them. */
const TOOL_ORDER: readonly ToolChoice[] = [
  "claude-code",
  "opencode",
  "codex",
  "pi",
  "hermes",
  "other",
]

/** What to check when the setup stays quiet, none of it naming one tool. */
const AGENT_CHECKS = [
  "Got a 401 back? The key was cut off: copy again and paste it whole.",
  "Seeing “command not found”? Install the tool first, then paste again.",
  "Tool asking you something first? Answer it, and the hello goes out.",
]

function labelOf(choice: ToolChoice): string {
  return choice === "other"
    ? "Other tool"
    : (CODING_TOOLS.find(({ id }) => id === choice)?.label ?? choice)
}

/**
 * The coding-agent step, as the product path's sibling: one panel with the
 * tool in its head, one paste that starts the tool on Otari and says hello,
 * and the line that waits for that request right under it. It fits the
 * window, so the page never has to scroll to show the wait.
 *
 * The paste is the tool's first run (`buildFirstRunPastes`); the lasting setup
 * a tool keeps is the guide's, and the plan welcome's.
 */
export function AgentSetupStep({
  baseUrl,
  models,
  commandKey,
  copiedAt,
  failure,
  keyError,
  isMinting,
  isLeaving,
  onCopied,
  onMint,
  onSwitchSource,
  onLater,
}: {
  baseUrl: string
  models: readonly ModelObject[]
  commandKey: CommandKey
  /** When the paste was last copied, which starts the wait. */
  copiedAt: number | undefined
  /** The last request's failure, while none has succeeded. */
  failure: SetupFailure | undefined
  keyError: unknown
  isMinting: boolean
  isLeaving: boolean
  /** The paste was copied, with the tool it starts. */
  onCopied: (tool: ToolChoice) => void
  onMint: () => void
  /** The other way to send; none where the journey offers one way. */
  onSwitchSource: (() => void) | undefined
  onLater: () => void
}) {
  const [tool, setTool] = useState<ToolChoice>("claude-code")
  // Keyed to the secret, so a rotated key arrives concealed.
  const [revealedKey, setRevealedKey] = useState<string | undefined>(undefined)
  const elapsed = useElapsedSeconds(copiedAt)
  // The key minted on arrival failed (the error above the panel says why), so
  // the panel's one action is making it again.
  const retryMint =
    commandKey.kind === "pending" && keyError && !isMinting ? (
      <Button variant="primary" size="sm" onPress={onMint}>
        Create API key
      </Button>
    ) : undefined
  const isStill = copiedAt !== undefined && elapsed >= STILL_LISTENING_SECONDS

  const model =
    pickCodingModels(models)[0] ??
    pickFirstModel(models)?.id ??
    SNIPPET_MODEL_PLACEHOLDER
  const isRevealed =
    commandKey.kind === "minted" && revealedKey === commandKey.key
  const build = (choice: ToolChoice, apiKey: string) =>
    choice === "other"
      ? buildOtherToolPaste({ baseUrl, apiKey })
      : buildFirstRunPastes({ baseUrl, apiKey, model })[choice]
  const shownKey = keyFor(commandKey, isRevealed)
  const shown = build(tool, shownKey)
  const copied =
    commandKey.kind === "pending"
      ? undefined
      : build(tool, keyFor(commandKey, true))
  const guide = CODING_TOOLS.find(({ id }) => id === tool)?.guide

  return (
    <>
      <StepHead
        title="Point your coding tool at Otari"
        sentence="Paste it into a terminal. Your tool starts on Otari and says hello."
      />
      <div className="flex w-full flex-col items-center gap-4 pt-8">
        <ErrorBanner error={keyError} />
        <CommandPanel
          label={
            <div className="flex items-center gap-4">
              <select
                aria-label="Coding tool"
                value={tool}
                onChange={(event) => setTool(event.target.value as ToolChoice)}
                className="text-caption text-code-foreground/75 hover:text-code-foreground min-h-11 cursor-pointer bg-transparent pr-1 outline-none focus-visible:underline md:min-h-8"
              >
                {TOOL_ORDER.map((choice) => (
                  // The list opens on the platform's own ground, which may be light.
                  <option
                    key={choice}
                    value={choice}
                    className="bg-surface text-foreground"
                  >
                    {labelOf(choice)}
                  </option>
                ))}
              </select>
              {guide ? (
                <a
                  href={guide}
                  target="_blank"
                  rel="noreferrer"
                  aria-label={`${labelOf(tool)} guide`}
                  className="text-code-foreground/60 hover:text-code-foreground focus-visible:text-code-foreground relative underline-offset-4 outline-none after:absolute after:-inset-x-2 after:-inset-y-3 after:content-[''] hover:underline focus-visible:underline"
                >
                  Guide
                </a>
              ) : null}
            </div>
          }
          shown={shown}
          copied={copied}
          isRevealed={isRevealed}
          onRevealChange={
            commandKey.kind === "minted"
              ? (next) => setRevealedKey(next ? commandKey.key : undefined)
              : undefined
          }
          onCopied={() => onCopied(tool)}
          action={retryMint}
          reserve={TOOL_ORDER.filter((choice) => choice !== tool).map(
            (choice) => build(choice, shownKey),
          )}
          footer={
            commandKey.kind === "working" ? (
              <KeyLine
                keySuffix={commandKey.suffix}
                replacesKey={commandKey.replacesKey}
                isPending={isMinting}
                onNewKey={onMint}
              />
            ) : commandKey.kind === "minted" ? (
              <p className="border-code-border text-caption text-code-foreground/60 border-t px-5 py-3">
                The copy includes your key. {SAVE_THE_KEY}
              </p>
            ) : undefined
          }
        />
        <ListeningLine
          subject={tool === "other" ? undefined : labelOf(tool)}
          suffix={commandKey.kind === "pending" ? undefined : commandKey.suffix}
          copiedAt={copiedAt}
          elapsed={elapsed}
          isStill={isStill}
          failure={failure}
          checks={AGENT_CHECKS}
        />
        {/* After a minute, the other way sits beside leaving: one row, so the
            checks above it still fit the window. */}
        <div
          className={
            isStill
              ? "flex w-full flex-col items-center gap-4 md:flex-row md:justify-center"
              : "pt-2"
          }
        >
          {isStill && onSwitchSource ? (
            <Button
              variant="ghost"
              onPress={onSwitchSource}
              className="border-control-border w-full border md:w-80"
            >
              Use Otari in my product instead
            </Button>
          ) : null}
          <QuietAction onPress={onLater} isPending={isLeaving}>
            I'll do this later
          </QuietAction>
        </div>
      </div>
    </>
  )
}
