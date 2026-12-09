import { useRef, useState } from "react"
import type { ModelObject } from "@/client"
import { Button } from "@/design-system/actions/Button"
import {
  CopyField,
  concealedFingerprint,
} from "@/design-system/actions/CopyField"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import type { SetupFailure } from "@/features/onboarding/setupFailureCopy"
import { useCliSetupAvailable } from "@/shared/api/oauthApps"
import { routeHref } from "@/shared/helpers/appLocation"
import { SNIPPET_MODEL_PLACEHOLDER } from "@/shared/helpers/requestSnippets"
import { usePrefersReducedMotion } from "@/shared/hooks/usePrefersReducedMotion"
import { buildCliSetupCommand, buildCliSetupPrompt } from "./agentPrompt"
import { CommandPanel } from "./CommandPanel"
import {
  CODING_TOOLS,
  KEY_FROM_ENVIRONMENT,
  pickCodingModels,
} from "./codingToolSetup"
import { pickFirstModel } from "./firstModel"
import { KeyLine } from "./KeyLine"
import { ListeningHelp, ListeningLine } from "./ListeningLine"
import { STILL_LISTENING_SECONDS, useElapsedSeconds } from "./listening"
import { QuietAction } from "./QuietAction"
import type { CommandKey } from "./SendStep"
import { StepHead } from "./StepHead"
import { CodingToolSetup, type ToolTab } from "./ToolTabs"

/** What the blocks show in place of a key the page does not have yet. */
const KEY_PLACEHOLDER = "<your-otari-key>"

/** What to check when the setup stays quiet, none of it naming one tool. */
const AGENT_CHECKS = [
  "Got a 401 back? The key was cut off: copy the block again and paste it whole.",
  "Nothing in the tool yet? Start it again so it reads the setup.",
  "Seeing “command not found”? Install the tool first, then run the setup again.",
]

/** What to check when `otari setup` stays quiet. */
const CLI_CHECKS = [
  "Waiting on the browser? Sign in or sign up there and approve the key. Setup waits fifteen minutes.",
  "Seeing “brew: command not found”? Install Homebrew from brew.sh, then run the command again.",
  "Run otari status to see whether it connected.",
]

type CliVersion = "command" | "prompt"

/**
 * The step where the gateway accepts `otari setup`: one command to run, or the
 * same ask as a prompt for a coding agent. The CLI gets its own key in the
 * browser, so no key is shown here.
 */
function CliSetup({
  baseUrl,
  copiedAt,
  failure,
  isLeaving,
  onCopied,
  onSwitchSource,
  onLater,
  onUseKey,
}: {
  baseUrl: string
  copiedAt: number | undefined
  failure: SetupFailure | undefined
  isLeaving: boolean
  onCopied: () => void
  onSwitchSource: (() => void) | undefined
  onLater: () => void
  onUseKey: () => void
}) {
  const [version, setVersion] = useState<CliVersion>("command")
  const elapsed = useElapsedSeconds(copiedAt)
  const isStill = copiedAt !== undefined && elapsed >= STILL_LISTENING_SECONDS
  const text =
    version === "command"
      ? buildCliSetupCommand(baseUrl)
      : buildCliSetupPrompt(baseUrl)
  return (
    <>
      <StepHead
        title="Connect your coding tool to Otari"
        sentence="Run one command. You sign in and approve a key in your browser, and Claude Code, Codex and OpenCode are set up."
      />
      <div className="flex w-full flex-col items-stretch gap-4 pt-6 text-left md:w-[40rem]">
        <CommandPanel
          label={
            <select
              aria-label="Version"
              value={version}
              onChange={(event) => setVersion(event.target.value as CliVersion)}
              className="text-caption text-code-foreground/75 hover:text-code-foreground min-h-11 cursor-pointer bg-transparent pr-1 outline-none focus-visible:underline md:min-h-8"
            >
              <option value="command" className="bg-surface text-foreground">
                Terminal command
              </option>
              <option value="prompt" className="bg-surface text-foreground">
                Prompt for your coding agent
              </option>
            </select>
          }
          shown={text}
          copied={text}
          copyLabel={version === "command" ? "Copy command" : "Copy prompt"}
          onCopied={onCopied}
          footer={
            <p className="border-code-border text-caption text-code-foreground/60 border-t px-5 py-3">
              The key never appears here: setup keeps it in your Keychain.
            </p>
          }
        />
        <ListeningLine
          suffix={undefined}
          copiedAt={copiedAt}
          elapsed={elapsed}
          isStill={isStill}
          failure={failure}
          checks={CLI_CHECKS}
        />
        {isStill && onSwitchSource ? (
          <div className="flex justify-center">
            <Button
              variant="ghost"
              onPress={onSwitchSource}
              className="border-control-border w-full border md:w-80"
            >
              Use Otari in my product instead
            </Button>
          </div>
        ) : null}
        <div className="flex flex-col items-center gap-1 pt-1">
          <QuietAction onPress={onUseKey}>
            Set up with an API key instead
          </QuietAction>
          <QuietAction onPress={onLater} isPending={isLeaving}>
            I'll do this later
          </QuietAction>
        </div>
      </div>
    </>
  )
}

/**
 * The coding-agent step: the setup key, the tool tabs and their paste, and the
 * line that waits for the first request. One page for every journey that can
 * choose a coding agent, so the owner, the plan invitation and the workspace
 * invitation all get the same setup the plan welcome dialog gives a subscriber.
 *
 * The key is the onboarding's own setup key (`setupKey.ts`), shown once while
 * this page holds it, or named by its ending when an earlier visit issued it:
 * then the product path's key line, as a row of the panel.
 * The wait starts on the first copied block and names the selected tool.
 */
export function AgentSetupStep({
  baseUrl,
  models,
  commandKey,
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
  models: readonly ModelObject[]
  commandKey: CommandKey
  /** When a block was last copied, which starts the wait. */
  copiedAt: number | undefined
  /** The last request's failure, while none has succeeded. */
  failure: SetupFailure | undefined
  keyError: unknown
  isMinting: boolean
  awaitsPress?: boolean
  isLeaving: boolean
  /** A block was copied, with the tool its tab names. */
  onCopied: (tool: ToolTab) => void
  onMint: () => void
  /** The other way to send; none where the journey offers one way. */
  onSwitchSource: (() => void) | undefined
  onLater: () => void
}) {
  const [tab, setTab] = useState<ToolTab>("opencode")
  const hasCli = useCliSetupAvailable()
  const [usesKey, setUsesKey] = useState(false)
  const elapsed = useElapsedSeconds(copiedAt)
  const isStill = copiedAt !== undefined && elapsed >= STILL_LISTENING_SECONDS
  const prefersReducedMotion = usePrefersReducedMotion()
  const status = useRef<HTMLDivElement>(null)
  const hasScrolled = useRef(false)

  const coding = pickCodingModels(models)
  const offered: [string, ...string[]] =
    coding.length > 0
      ? (coding as [string, ...string[]])
      : [pickFirstModel(models)?.id ?? SNIPPET_MODEL_PLACEHOLDER]
  const names = Object.fromEntries(
    models.map((model) => [model.id, model.name ?? model.id]),
  )

  const tool = CODING_TOOLS.find(({ id }) => id === tab)
  const mintedKey = commandKey.kind === "minted" ? commandKey.key : undefined
  // Keyed to the secret, so a rotated key arrives concealed rather than open
  // under a reveal someone asked for of the one before it.
  const [revealedKey, setRevealedKey] = useState<string | undefined>(undefined)
  const isRevealed = mintedKey !== undefined && revealedKey === mintedKey
  const concealedKey =
    commandKey.kind === "minted"
      ? concealedFingerprint(commandKey.prefix, commandKey.suffix)
      : KEY_PLACEHOLDER
  const shownKey =
    commandKey.kind === "minted"
      ? isRevealed
        ? commandKey.key
        : concealedKey
      : commandKey.kind === "working"
        ? KEY_FROM_ENVIRONMENT
        : KEY_PLACEHOLDER
  const copyKey =
    commandKey.kind === "minted"
      ? commandKey.key
      : commandKey.kind === "working"
        ? KEY_FROM_ENVIRONMENT
        : undefined
  const suffix = commandKey.kind === "pending" ? undefined : commandKey.suffix

  const copiedBlock = () => {
    onCopied(tab)
    // The status sits just under the fold on a tall tab; bring it in once,
    // without moving focus, so the wait is seen to start.
    if (hasScrolled.current) return
    hasScrolled.current = true
    status.current?.scrollIntoView({
      behavior: prefersReducedMotion ? "auto" : "smooth",
      block: "nearest",
    })
  }

  const keyNote = (
    <p className="text-caption text-subtle">
      Shown once, so copy it now. It can call models, search the web, fetch
      pages and run code. To turn any of these off for this key, or to create
      more keys, go to the{" "}
      <a
        href={routeHref("/keys")}
        target="_blank"
        rel="noreferrer"
        className="text-link hover:text-link-hover font-semibold underline underline-offset-2"
      >
        API keys
      </a>{" "}
      page.
      {commandKey.kind === "minted" && commandKey.expiryNote
        ? ` ${commandKey.expiryNote}`
        : ""}
    </p>
  )
  const keyLine =
    commandKey.kind === "working" ? (
      <KeyLine
        keySuffix={commandKey.suffix}
        replacesKey={commandKey.replacesKey}
        isPending={isMinting}
        onNewKey={onMint}
      />
    ) : undefined
  const listening = (placement: "page" | "panel") => (
    <ListeningLine
      subject={tool?.label}
      suffix={suffix}
      copiedAt={copiedAt}
      elapsed={elapsed}
      isStill={isStill}
      failure={failure}
      checks={AGENT_CHECKS}
      placement={placement}
    />
  )

  // Until the gateway answers, either page could be the right one: showing the
  // key page first swaps it out from under whoever starts reading or copying it.
  if (hasCli === undefined) return null

  if (hasCli && !usesKey) {
    return (
      <CliSetup
        baseUrl={baseUrl}
        copiedAt={copiedAt}
        failure={failure}
        isLeaving={isLeaving}
        onCopied={() => onCopied(tab)}
        onSwitchSource={onSwitchSource}
        onLater={onLater}
        onUseKey={() => {
          setUsesKey(true)
          if (commandKey.kind === "pending") onMint()
        }}
      />
    )
  }

  return (
    <>
      <StepHead
        title="Point your coding tool at Otari"
        sentence="Pick your tool and paste the setup. Your first request goes out through Otari."
      />
      <div className="flex w-full flex-col items-stretch gap-4 pt-6 text-left md:w-[40rem]">
        <ErrorBanner error={keyError} />
        <div className="flex flex-col gap-6">
          {commandKey.kind === "minted" ? (
            <div className="flex flex-col gap-1">
              <CopyField
                label="Your API key"
                value={commandKey.key}
                concealed={concealedKey}
                isRevealed={isRevealed}
                onRevealChange={(next) =>
                  setRevealedKey(next ? mintedKey : undefined)
                }
              />
              {keyNote}
            </div>
          ) : commandKey.kind === "working" ? null : (keyError ||
              awaitsPress) &&
            !isMinting ? (
            <div className="flex flex-col items-start gap-2">
              <span className="text-caption">Your API key</span>
              <Button variant="primary" onPress={onMint}>
                Create API key
              </Button>
            </div>
          ) : (
            <div className="flex flex-col gap-1">
              <span className="text-caption">Your API key</span>
              <span role="status" className="text-body text-muted py-1">
                Creating your key…
              </span>
              {keyNote}
            </div>
          )}
          <div className="flex flex-col">
            <CodingToolSetup
              baseUrl={baseUrl}
              shownKey={shownKey}
              copyKey={copyKey}
              models={offered}
              names={names}
              tab={tab}
              onTabChange={setTab}
              labelClassName="text-caption"
              arrangement="panel"
              onBlockCopied={copiedBlock}
              status={
                <>
                  {keyLine}
                  <div ref={status}>{listening("panel")}</div>
                </>
              }
            />
            {tool === undefined ? (
              <div ref={status} className="flex flex-col gap-6 pt-6">
                {keyLine ? (
                  // The panel's row on its own, where "Other" has no panel.
                  <div className="border-code-border bg-code-surface text-code-foreground border [&>div]:border-t-0">
                    {keyLine}
                  </div>
                ) : null}
                {listening("page")}
              </div>
            ) : isStill || failure ? (
              <div className="flex flex-col gap-3.5 pt-3.5">
                <ListeningHelp
                  isStill={isStill}
                  failure={failure}
                  checks={AGENT_CHECKS}
                />
              </div>
            ) : null}
            {isStill && onSwitchSource ? (
              <div className="flex justify-center pt-5">
                <Button
                  variant="ghost"
                  onPress={onSwitchSource}
                  className="border-control-border w-full border md:w-80"
                >
                  Use Otari in my product instead
                </Button>
              </div>
            ) : null}
            <div className="flex justify-center pt-3">
              <QuietAction onPress={onLater} isPending={isLeaving}>
                I'll do this later
              </QuietAction>
            </div>
          </div>
        </div>
      </div>
    </>
  )
}
