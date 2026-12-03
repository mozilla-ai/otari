import { type ReactNode, useEffect, useRef, useState } from "react"
import {
  FiCheck,
  FiCopy,
  FiMessageSquare,
  FiMonitor,
  FiShare,
} from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import { copyToClipboard } from "@/design-system/helpers/clipboard"
import { LANDING_SOURCE } from "@/features/onboarding/setupTransition"
import { canShare, resumeLink, shareLink } from "./phoneHandoff"
import { QuietAction } from "./QuietAction"
import { StepHead } from "./StepHead"

const COPIED_MS = 2_000

/** The desktop source card: icon, title, line, then this card's action. Inline padding is 14px so the line stays one row on a 375px phone. */
function ChoiceCard({
  icon,
  title,
  body,
  accent = false,
  children,
}: {
  icon: ReactNode
  title: string
  body: string
  accent?: boolean
  children: ReactNode
}) {
  return (
    <section
      aria-label={title}
      className={`border-border-strong bg-surface flex flex-col gap-5 border px-3.5 py-4 ${accent ? "border-t-accent border-t-2" : ""}`}
    >
      <div className="flex flex-col gap-4">
        <span className="text-subtle shrink-0" aria-hidden>
          {icon}
        </span>
        <div className="flex flex-col gap-1">
          <span className="text-title">{title}</span>
          <span className="text-caption text-subtle text-pretty">{body}</span>
        </div>
      </div>
      {children}
    </section>
  )
}

/** Where the phone sends the person: the link went out, or what to do with it. */
export type PhoneStage = "choose" | "returning" | "sent"

type Copy = "idle" | "copied" | "failed"

/**
 * A phone-sized window has no terminal, so the first request is not offered
 * here at all: no fork, no command, no prompt. The person sends themselves the
 * link to a computer, where the flow picks up at the fork, or tries Otari in
 * the Playground meanwhile, which never counts as the first request. Nothing
 * here retires the flow (`phoneHandoff.ts`).
 *
 * - `choose`: "Your next step needs a computer".
 * - `returning`: the same choice when the phone comes back before the first
 *   request, as "Welcome back".
 * - `sent`: where to open the link, while the page keeps listening; a request
 *   from the computer turns it into "It worked on your computer".
 */
export function PhoneStep({
  stage,
  host,
  email,
  workspaceName,
  playgroundLine,
  hasFinePointer,
  onSent,
  onPlayground,
  onLater,
}: {
  stage: PhoneStage
  /** This dashboard's host: a region has its own. */
  host: string
  email: string | undefined
  workspaceName: string | undefined
  /** What the Playground costs this person, said only where it is known. */
  playgroundLine: string
  /** A narrow window with a mouse: maybe a computer after all. */
  hasFinePointer: boolean
  onSent: (how: "share" | "copy") => void
  onPlayground: () => void
  onLater: () => void
}) {
  const [problem, setProblem] = useState<string | undefined>(undefined)
  const [copy, setCopy] = useState<Copy>("idle")
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  const sharing = canShare()

  const send = async () => {
    setProblem(undefined)
    const outcome = await shareLink()
    if (outcome === "shared") onSent("share")
    // Closing the sheet is not an error: the choice stays.
    if (outcome === "failed") {
      setProblem(
        `The share sheet did not open. Copy the link, or go to ${host} on your computer.`,
      )
    }
  }
  const copyLink = async () => {
    setProblem(undefined)
    clearTimeout(timer.current)
    if (await copyToClipboard(resumeLink())) {
      setCopy("copied")
      timer.current = setTimeout(() => setCopy("idle"), COPIED_MS)
      onSent("copy")
      return
    }
    setCopy("failed")
    if (stage !== "sent") {
      setProblem(
        `The link could not be copied here. Go to ${host} on your computer instead.`,
      )
    }
  }

  if (stage === "sent") {
    return (
      <>
        <StepHead
          title="Open it on your computer"
          sentence="Sign in there and setup picks up at your first call."
        />
        <div className="flex w-full flex-col gap-4 pt-8">
          <div className="border-border-strong bg-surface flex flex-col gap-3 border p-4">
            <p className="text-caption text-subtle">
              No link handy? On any computer, go to
            </p>
            <p className="text-mono-figure text-foreground break-all">{host}</p>
            {email ? (
              <p className="text-caption text-subtle">
                and sign in as{" "}
                <span className="text-foreground font-semibold break-all">
                  {email}
                </span>
              </p>
            ) : null}
            <div className="flex gap-2 pt-1">
              <Button
                variant="ghost"
                onPress={() => void copyLink()}
                className={`border-border-strong min-h-11 flex-1 border ${copy === "copied" ? "bg-success-subtle text-success" : ""}`}
              >
                {copy === "copied" ? (
                  <FiCheck aria-hidden size={16} />
                ) : (
                  <FiCopy aria-hidden size={16} />
                )}
                {copy === "copied"
                  ? "Link copied"
                  : copy === "failed"
                    ? "Copy did not work"
                    : "Copy link"}
              </Button>
              {sharing ? (
                <Button
                  variant="ghost"
                  onPress={() => void send()}
                  className="border-border-strong min-h-11 flex-1 border"
                >
                  Share again
                </Button>
              ) : null}
            </div>
          </div>
          {/* Where the landing's wave rises from (`PageFrame`). */}
          <div
            className="flex items-start gap-2.5"
            {...{ [LANDING_SOURCE]: "" }}
          >
            <span
              className="relative mt-1 flex size-3.5 shrink-0 items-center justify-center"
              aria-hidden
            >
              <span
                className="first-run-listen bg-primary-subtle absolute inset-0"
                data-state="listening"
              />
              <span className="bg-accent relative size-1.5" />
            </span>
            <p className="text-caption">
              Keep this open and it shows your first call when it lands.
            </p>
          </div>
          {problem ? (
            <p role="alert" className="text-caption text-danger">
              {problem}
            </p>
          ) : null}
          <Button
            variant="ghost"
            size="lg"
            onPress={onPlayground}
            className="border-control-border w-full border"
          >
            Try the Playground meanwhile
          </Button>
          <div className="flex justify-center">
            <QuietAction onPress={onLater}>I'll do this later</QuietAction>
          </div>
        </div>
      </>
    )
  }

  const isReturning = stage === "returning"
  return (
    <>
      <StepHead
        title={isReturning ? "Welcome back" : "Your next step needs a computer"}
        sentence={
          isReturning
            ? `${workspaceName ?? "Your workspace"} is ready. Its first call happens on a computer; until then, you can try it here.`
            : "Connecting your code takes a terminal. You can still try Otari here, in the Playground."
        }
      />
      <div className="flex w-full flex-col gap-4 pt-8">
        <ChoiceCard
          icon={<FiMonitor size={18} />}
          title="Continue on a computer"
          body="Send yourself the link. Setup picks up right here."
          accent
        >
          <div className="flex flex-col gap-1">
            {sharing ? (
              <>
                <Button
                  variant="primary"
                  size="lg"
                  onPress={() => void send()}
                  className="w-full"
                >
                  <FiShare aria-hidden size={16} />
                  Send the link to my computer
                </Button>
                <div className="otari-setup-actions flex justify-center">
                  <Button
                    variant="ghost"
                    onPress={() => void copyLink()}
                    className="text-link min-h-11"
                  >
                    Copy link instead
                  </Button>
                </div>
              </>
            ) : (
              <Button
                variant="primary"
                size="lg"
                onPress={() => void copyLink()}
                className="w-full"
              >
                Copy link
              </Button>
            )}
          </div>
          {problem ? (
            <p role="alert" className="text-caption text-danger">
              {problem}
            </p>
          ) : null}
        </ChoiceCard>
        <ChoiceCard
          icon={<FiMessageSquare size={18} />}
          title="Try it in the Playground"
          body={playgroundLine}
        >
          <Button
            variant="ghost"
            size="lg"
            onPress={onPlayground}
            className="border-control-border w-full border"
          >
            Open the Playground
          </Button>
        </ChoiceCard>
        <div className="flex justify-center">
          <QuietAction onPress={onLater}>
            {isReturning ? "Go to Activity" : "I'll do this later"}
          </QuietAction>
        </div>
        {hasFinePointer ? (
          <p className="border-border text-caption text-subtle text-pretty border-t pt-4 text-center">
            Already on a computer? Make this window wider to set up here.
          </p>
        ) : null}
      </div>
    </>
  )
}
