import { type ReactNode, useEffect, useRef, useState } from "react"
import { FiCheck, FiCopy, FiEye, FiEyeOff } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import {
  CONCEALED_SECRET,
  concealedFingerprint,
} from "@/design-system/actions/CopyField"
import { copyToClipboard } from "@/design-system/helpers/clipboard"
import { buildKeyLine } from "./agentPrompt"
import { KeyLine } from "./KeyLine"
import type { CommandKey } from "./SendStep"

const COPIED_MS = 2_000
/** Long enough to read "Copied" on the key line before it folds away. */
const FOLD_AFTER_MS = 700

/** Copies, says so for two seconds, and reports whether it landed. */
function useCopy() {
  const [isCopied, setIsCopied] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  const copy = async (text: string) => {
    if (!(await copyToClipboard(text))) return false
    setIsCopied(true)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setIsCopied(false), COPIED_MS)
    return true
  }
  return { isCopied, copy }
}

/** A copy control on the code ground: filled only when it is the next thing to do. */
function CopyButton({
  label,
  isCopied,
  isNext,
  isDisabled = false,
  onPress,
  buttonRef,
}: {
  label: string
  isCopied: boolean
  isNext: boolean
  isDisabled?: boolean
  onPress: () => void
  buttonRef?: React.Ref<HTMLButtonElement>
}) {
  const isFilled = isNext && !isCopied
  return (
    <Button
      ref={buttonRef}
      variant={isFilled ? "primary" : "ghost"}
      size="sm"
      isDisabled={isDisabled}
      onPress={onPress}
      className={
        isFilled
          ? "shrink-0"
          : "border-code-border text-code-foreground hover:bg-code-control min-h-11 shrink-0 border md:min-h-8"
      }
    >
      {isCopied ? (
        <FiCheck size={14} aria-hidden />
      ) : (
        <FiCopy size={14} aria-hidden />
      )}
      {isCopied ? "Copied" : label}
    </Button>
  )
}

/** A part's square: its number while ahead or current, a check once done. */
function PartMark({ n, state }: { n: number; state: "done" | "now" | "next" }) {
  return (
    <span
      role="img"
      aria-label={`Step ${n}, ${state}`}
      className={`text-mono-micro flex size-5 shrink-0 items-center justify-center border ${
        state === "done"
          ? "border-success bg-success text-code-surface"
          : state === "now"
            ? "border-accent text-code-foreground"
            : "border-code-border text-code-foreground/60"
      }`}
    >
      {state === "done" ? <FiCheck size={12} aria-hidden /> : n}
    </span>
  )
}

/** The mono overline that says where a piece of text goes. */
function Place({
  children,
  isWaiting,
}: {
  children: string
  isWaiting: boolean
}) {
  return (
    <p
      className={`text-mono-micro tracking-[0.1em] uppercase ${isWaiting ? "text-code-foreground/60" : "text-code-foreground/75"}`}
    >
      {children}
    </p>
  )
}

/**
 * The agent prompt as a relay: one thing is lit at a time. First the line
 * that sets the key, in the terminal the agent starts from, so the key never
 * enters the prompt (it would reach the agent's model provider and stay in its
 * transcript). Once that line is copied it folds to a receipt and the prompt
 * takes over with the only filled button. The prompt is readable throughout,
 * only quieter while it waits.
 *
 * A key whose secret this page no longer holds has no line to copy: the part
 * says which key the prompt will use, offers a new one, and "It's set" moves
 * on.
 */
export function AgentPromptPanel({
  label,
  commandKey,
  prompt,
  isMinting,
  onMint,
  onPromptCopied,
}: {
  /** The panel's head: the switch between ways of sending. */
  label: ReactNode
  commandKey: CommandKey
  prompt: string
  isMinting: boolean
  onMint: () => void
  /** The prompt was copied: the page starts waiting for its request. */
  onPromptCopied: () => void
}) {
  const [isRevealed, setIsRevealed] = useState(false)
  const [isKeyDone, setIsKeyDone] = useState(false)
  const [isKeyOpen, setIsKeyOpen] = useState(true)
  const mintedKey = commandKey.kind === "minted" ? commandKey.key : undefined
  const [keyOnPanel, setKeyOnPanel] = useState(mintedKey)
  if (mintedKey !== keyOnPanel) {
    setKeyOnPanel(mintedKey)
    setIsKeyDone(false)
    setIsKeyOpen(true)
  }
  const keyCopy = useCopy()
  const promptCopy = useCopy()
  const keyPart = useRef<HTMLDivElement>(null)
  const promptButton = useRef<HTMLButtonElement>(null)
  const foldTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const [movesFocus, setMovesFocus] = useState(false)
  // Where focus was when the key line was copied: still there at the fold
  // means nobody has moved on.
  const focusAtPress = useRef<Element | null>(null)
  useEffect(() => () => clearTimeout(foldTimer.current), [])
  // Focus follows the fold when it was in the part that folded away (or had
  // already dropped to the page), so someone reading elsewhere keeps their place.
  useEffect(() => {
    if (!movesFocus || isKeyOpen) return
    // A frame later: the button that had focus was just removed, and the
    // browser settles that loss first.
    const frame = requestAnimationFrame(() => {
      setMovesFocus(false)
      promptButton.current?.focus()
    })
    return () => cancelAnimationFrame(frame)
  }, [movesFocus, isKeyOpen])

  const isExisting = commandKey.kind === "working"
  const fold = () => {
    // Unless they have since moved on to something else on the page.
    const active = document.activeElement
    setMovesFocus(
      active === null ||
        active === document.body ||
        active === focusAtPress.current ||
        keyPart.current?.contains(active) === true,
    )
    setIsKeyDone(true)
    setIsKeyOpen(false)
  }
  const shownKey =
    commandKey.kind === "minted"
      ? isRevealed
        ? commandKey.key
        : concealedFingerprint(commandKey.prefix, commandKey.suffix)
      : CONCEALED_SECRET

  return (
    <div className="border-code-border bg-code-surface text-code-foreground flex w-full min-w-0 flex-col border md:w-[40rem]">
      <div className="border-code-border bg-code-control flex min-h-12 items-center border-b pr-2 pl-4">
        <div className="text-caption text-code-foreground/75 min-w-0">
          {label}
        </div>
      </div>
      {isKeyOpen ? (
        <div
          ref={keyPart}
          className={`border-code-border flex flex-col gap-2.5 px-5 pt-4 pb-4 ${isExisting ? "" : "border-b"}`}
        >
          <div className="flex items-center gap-2.5">
            <PartMark n={1} state="now" />
            <Place isWaiting={false}>
              In the terminal you start your agent from
            </Place>
          </div>
          {isExisting ? (
            <div className="border-code-border flex min-w-0 items-center gap-1 border py-0.5 pr-1 pl-3">
              <code className="text-mono-caption min-w-0 flex-1 truncate">
                export OTARI_API_KEY=your API key
              </code>
              <Button
                variant="primary"
                size="sm"
                onPress={fold}
                className="shrink-0"
              >
                It's set
              </Button>
            </div>
          ) : (
            <div className="border-code-border flex min-w-0 items-center gap-1 border py-0.5 pr-1 pl-3">
              <code className="text-mono-caption min-w-0 flex-1 truncate">
                {buildKeyLine(shownKey)}
              </code>
              {commandKey.kind === "minted" ? (
                <Button
                  variant="ghost"
                  isIconOnly
                  aria-label={isRevealed ? "Hide the key" : "Show the key"}
                  onPress={() => setIsRevealed(!isRevealed)}
                  className="text-code-foreground/75 hover:text-code-foreground min-h-11 min-w-11 shrink-0 md:min-h-8 md:min-w-8"
                >
                  {isRevealed ? <FiEyeOff size={14} /> : <FiEye size={14} />}
                </Button>
              ) : null}
              <CopyButton
                label="Copy key line"
                isCopied={keyCopy.isCopied}
                isNext={!isKeyDone}
                isDisabled={commandKey.kind !== "minted"}
                onPress={() => {
                  if (commandKey.kind !== "minted") return
                  focusAtPress.current = document.activeElement
                  void keyCopy
                    .copy(buildKeyLine(commandKey.key))
                    .then((isCopied) => {
                      if (!isCopied) return
                      clearTimeout(foldTimer.current)
                      foldTimer.current = setTimeout(fold, FOLD_AFTER_MS)
                    })
                }}
              />
            </div>
          )}
          {isExisting ? null : (
            <p className="text-caption text-code-foreground/75">
              Run it there, or add it to your project’s{" "}
              <code className="font-mono">.env</code>. It can’t be shown again
              once you leave this page, so keep it somewhere safe.
              {commandKey.kind === "minted" && commandKey.expiryNote
                ? ` ${commandKey.expiryNote}`
                : ""}
            </p>
          )}
        </div>
      ) : (
        // What is done, and the way back to it.
        <div className="first-run-fold border-code-border flex min-h-12 items-center gap-2.5 border-b py-1 pr-2 pl-5">
          <PartMark n={1} state="done" />
          <p className="text-caption text-code-foreground/75 min-w-0 flex-1">
            {isExisting
              ? "Key set in the terminal you start your agent from."
              : "Key line copied. Run it in the terminal you start your agent from."}
          </p>
          {/* Edgeless, as the key line's own quiet actions are. */}
          <div className="otari-actions shrink-0">
            <Button
              variant="ghost"
              size="sm"
              onPress={() => setIsKeyOpen(true)}
              className="text-code-foreground/75 hover:text-code-foreground min-h-11 shrink-0 underline-offset-4 hover:underline md:min-h-8"
            >
              Show it again
            </Button>
          </div>
        </div>
      )}
      {isKeyOpen && commandKey.kind === "working" ? (
        // Which key the prompt will use, and a way to a new one.
        <div className="border-code-border border-b">
          <KeyLine
            keySuffix={commandKey.suffix}
            replacesKey={commandKey.replacesKey}
            isPending={isMinting}
            onNewKey={onMint}
          />
        </div>
      ) : null}
      <section
        aria-label="Prompt"
        className="flex flex-col gap-2.5 px-5 pt-4 pb-5"
      >
        <div className="flex min-h-8 items-center gap-2.5">
          <PartMark n={2} state={isKeyDone ? "now" : "next"} />
          <Place isWaiting={!isKeyDone}>In your agent, in your project</Place>
          <div className="flex flex-1 justify-end">
            {isKeyDone ? (
              <div className="first-run-fold">
                <CopyButton
                  buttonRef={promptButton}
                  label="Copy prompt"
                  isCopied={promptCopy.isCopied}
                  isNext
                  onPress={() =>
                    void promptCopy.copy(prompt).then((isCopied) => {
                      if (isCopied) onPromptCopied()
                    })
                  }
                />
              </div>
            ) : (
              <p className="text-caption text-code-foreground/60">
                {isExisting ? "After your key is set" : "After the key line"}
              </p>
            )}
          </div>
        </div>
        {/* Quieter while it waits, still readable: it is what they will paste. */}
        <pre
          className={`text-mono-caption leading-[1.3125rem] whitespace-pre-wrap [overflow-wrap:anywhere] ${isKeyDone ? "text-code-foreground" : "text-code-foreground/65"}`}
        >
          {prompt}
        </pre>
      </section>
    </div>
  )
}
