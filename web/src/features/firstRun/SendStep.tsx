import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import {
  CONCEALED_SECRET,
  concealedFingerprint,
} from "@/design-system/actions/CopyField"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import type { SetupFailure } from "@/features/onboarding/setupFailureCopy"
import { SNIPPET_KEY_ENV_VAR } from "@/shared/helpers/requestSnippets"
import { AgentPromptPanel } from "./AgentPromptPanel"
import { CommandPanel } from "./CommandPanel"
import { KEY_FROM_ENVIRONMENT } from "./codingToolSetup"
import {
  buildFirstCommand,
  CODE_LANGUAGES,
  type CodeLanguage,
} from "./firstCommand"
import { KeyLine } from "./KeyLine"
import { ListeningLine } from "./ListeningLine"
import { STILL_LISTENING_SECONDS, useElapsedSeconds } from "./listening"
import { QuietAction } from "./QuietAction"
import { StepHead } from "./StepHead"

/** The key the command carries. */
export type CommandKey =
  /**
   * Minted on this visit: its secret is here, shown once. `expiryNote` says
   * when it expires, or is "" for a key that never does.
   */
  | {
      kind: "minted"
      key: string
      prefix?: string
      suffix?: string
      expiryNote: string
    }
  /** One that already works, whose secret is not here: the command reads the variable. */
  | { kind: "working"; suffix: string; replacesKey: boolean }
  /** On its way. */
  | { kind: "pending" }

const CUT_OFF_CHECK =
  "Got a 401 back? The key was cut off: copy again and paste it whole."

/**
 * What each way of sending says under the title, and what to check when it
 * stays quiet. Every terminal option is one paste that runs with nothing to
 * install; the program ones hold code that works as is in a file.
 */
const LANGUAGE_COPY: Record<
  CodeLanguage,
  { sentence: string; checks: (keyIsExported: boolean) => string[] }
> = {
  curl: {
    sentence: "Paste it into a terminal and press Enter.",
    checks: (keyIsExported) => [
      CUT_OFF_CHECK,
      exportCheck(keyIsExported),
      "Seeing “command not found”? This terminal has no curl.",
    ],
  },
  "agent-prompt": {
    sentence:
      "It wires Otari into your code and sends the first request. Your API key stays in your terminal, never in the prompt.",
    checks: () => [
      "Did your agent stop after editing files? Ask it to send the request now and print the reply.",
      "Did it ask for network access, or say the request was blocked? Allow it, then ask it to send the request again.",
      `Got a 401? ${SNIPPET_KEY_ENV_VAR} is not set where your agent runs. Set it there and start the agent again.`,
    ],
  },
  python: {
    sentence: "Paste it into a terminal: python3 runs it, nothing to install.",
    checks: (keyIsExported) => [
      CUT_OFF_CHECK,
      exportCheck(keyIsExported),
      "Seeing “command not found: python3”? Install Python 3, or pick cURL.",
    ],
  },
  typescript: {
    sentence:
      "Paste it into a terminal: Node 18 or later runs it, nothing to install.",
    checks: (keyIsExported) => [
      CUT_OFF_CHECK,
      exportCheck(keyIsExported),
      "Seeing “command not found: node” or “fetch is not defined”? Install Node 18 or later, or pick cURL.",
    ],
  },
}

function exportCheck(keyIsExported: boolean): string {
  return keyIsExported
    ? "Did the whole paste run in one terminal, the export line included?"
    : `Is ${SNIPPET_KEY_ENV_VAR} set in the terminal you ran it in?`
}

/** Said wherever the copy carries a key this page holds only until it is left. */
const SAVE_THE_KEY =
  "It can’t be shown again once you leave this page, so keep it somewhere safe."

function keyFor(key: CommandKey, isRevealed: boolean): string {
  if (key.kind === "working") return KEY_FROM_ENVIRONMENT
  if (key.kind === "pending") return CONCEALED_SECRET
  return isRevealed ? key.key : concealedFingerprint(key.prefix, key.suffix)
}

function suffixOf(key: CommandKey): string | undefined {
  return key.kind === "pending" ? undefined : key.suffix
}

/**
 * The first request from the person's own code: one command that runs as
 * pasted with the key in it, and a line that says what the page is waiting for.
 * After a minute with nothing, a few things to check and the other way to send.
 */
export function SendStep({
  baseUrl,
  model,
  commandKey,
  language,
  onLanguageChange,
  copiedAt,
  failure,
  keyError,
  isMinting,
  awaitsPress = false,
  isLeaving,
  onCopied,
  onMint,
  onSwitchSource,
  onLater,
}: {
  baseUrl: string
  /** The model the command names. */
  model: string | undefined
  commandKey: CommandKey
  language: CodeLanguage
  onLanguageChange: (language: CodeLanguage) => void
  /** When the command was last copied, which starts the wait. */
  copiedAt: number | undefined
  /** The last request's failure, while none has succeeded. */
  failure: SetupFailure | undefined
  keyError: unknown
  isMinting: boolean
  /** The command waits for a press to make its key: a source this visit did not choose. */
  awaitsPress?: boolean
  isLeaving: boolean
  onCopied: () => void
  onMint: () => void
  /** The other way to send; none where the journey offers one way. */
  onSwitchSource: (() => void) | undefined
  onLater: () => void
}) {
  const [isRevealed, setIsRevealed] = useState(false)
  const elapsed = useElapsedSeconds(copiedAt)
  // No key yet because the one made on arrival failed (the error above the
  // panel says why) or because this visit never made one: the panel's one
  // action is making it.
  const retryMint =
    commandKey.kind === "pending" && (keyError || awaitsPress) && !isMinting ? (
      <Button variant="primary" size="sm" onPress={onMint}>
        Create API key
      </Button>
    ) : undefined
  const isStill = copiedAt !== undefined && elapsed >= STILL_LISTENING_SECONDS

  const build = (apiKey: string) =>
    buildFirstCommand({ language, baseUrl, apiKey, model })
  const shown = build(keyFor(commandKey, isRevealed))
  const copied =
    commandKey.kind === "pending" ? undefined : build(keyFor(commandKey, true))
  const suffix = suffixOf(commandKey)
  const isPrompt = language === "agent-prompt"
  const checks = LANGUAGE_COPY[language].checks(commandKey.kind !== "working")
  const picker = (
    <select
      aria-label="Language"
      value={language}
      onChange={(event) => onLanguageChange(event.target.value as CodeLanguage)}
      className="text-caption text-code-foreground/75 hover:text-code-foreground min-h-11 cursor-pointer bg-transparent pr-1 outline-none focus-visible:underline md:min-h-8"
    >
      {CODE_LANGUAGES.map(({ id, label }) => (
        // The list opens on the platform's own ground, which may be light.
        <option key={id} value={id} className="bg-surface text-foreground">
          {label}
        </option>
      ))}
    </select>
  )

  return (
    <>
      <StepHead
        title={
          isPrompt
            ? "Let your coding agent connect your project"
            : "Make your first call with your API key"
        }
        sentence={LANGUAGE_COPY[language].sentence}
      />
      <div className="flex w-full flex-col items-center gap-4 pt-8">
        <ErrorBanner error={keyError} />
        {isPrompt && retryMint ? (
          // The prompt's panel has no action of its own to give it.
          <Button variant="primary" onPress={onMint}>
            Create API key
          </Button>
        ) : null}
        {isPrompt ? (
          <AgentPromptPanel
            label={picker}
            commandKey={commandKey}
            prompt={shown}
            isMinting={isMinting}
            onMint={onMint}
            onPromptCopied={onCopied}
          />
        ) : (
          <CommandPanel
            label={picker}
            shown={shown}
            copied={copied}
            isRevealed={isRevealed}
            onRevealChange={
              commandKey.kind === "minted" ? setIsRevealed : undefined
            }
            onCopied={onCopied}
            action={retryMint}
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
                  {commandKey.expiryNote ? ` ${commandKey.expiryNote}` : ""}
                </p>
              ) : undefined
            }
          />
        )}
        <ListeningLine
          suffix={suffix}
          copiedAt={copiedAt}
          elapsed={elapsed}
          isStill={isStill}
          failure={failure}
          checks={checks}
        />
        {/* After a minute, the other way sits beside leaving: one row, so the
            checks above it still fit the window. */}
        <div
          className={
            isStill
              ? "flex w-full flex-col items-center gap-4 md:flex-row md:justify-center"
              : "pt-6"
          }
        >
          {isStill && onSwitchSource ? (
            <Button
              variant="ghost"
              onPress={onSwitchSource}
              className="border-control-border w-full border md:w-80"
            >
              Use Otari in my coding agent instead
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
