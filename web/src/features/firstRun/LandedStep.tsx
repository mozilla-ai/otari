import type { CSSProperties, ReactNode } from "react"
import { FiCheck, FiChevronRight } from "react-icons/fi"
import type { WorkspaceActivation } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { formatRelative } from "@/shared/helpers/format"
import { useCountUp } from "./countUp"
import { useLandingPhaseValue } from "./landingPhase"
import { StepHead } from "./StepHead"

type Attempt = NonNullable<WorkspaceActivation["activation_attempt"]>

/** A receipt figure: its final value, its last shown place, and how it is written. */
export interface Figure {
  label: string
  value: number
  step: number
  format: (value: number) => string
}

/** Where to go once the request has landed. */
export interface NextStep {
  icon: ReactNode
  title: string
  body: string
  onPress: () => void
}

/**
 * Dollars to as many places as a sub-cent figure needs to read as itself: at
 * least four, and up to six so a first request's millionths are not rounded
 * to zero.
 */
export function sharedPlaces(values: readonly number[]): number {
  const smallest = values
    .filter((value) => value > 0 && value < 0.01)
    .reduce((min, value) => Math.min(min, value), Number.POSITIVE_INFINITY)
  if (!Number.isFinite(smallest)) return 4
  return Math.min(6, Math.max(4, Math.ceil(-Math.log10(smallest))))
}

export function formatDollars(value: number, places: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    minimumFractionDigits: places,
    maximumFractionDigits: places,
  }).format(value)
}

/** When the request arrived, as the receipt says it: "just now" for the first minute. */
export function receivedWhen(
  occurredAt: string | null | undefined,
  now = Date.now(),
): string | undefined {
  if (!occurredAt) return undefined
  const at = new Date(occurredAt).getTime()
  if (Number.isNaN(at)) return undefined
  return now - at < 60_000 ? "just now" : formatRelative(occurredAt, now)
}

/**
 * A figure in teal ink while the receipt is tinted, then in the page's ink:
 * the two are crossfaded, which keeps the change to opacity.
 */
function Ink({ children }: { children: ReactNode }) {
  return (
    <span className="relative block">
      <span className="first-run-ink-base block">{children}</span>
      <span
        aria-hidden
        className="first-run-ink-teal text-primary-subtle-foreground absolute inset-0"
      >
        {children}
      </span>
    </span>
  )
}

/** Milliseconds under a second, else seconds to two places, as the dashboard writes latency. */
function latencyFigure(ms: number): Figure {
  return ms < 1_000
    ? {
        label: "Latency",
        value: ms,
        step: 1,
        format: (value) => `${Math.round(value)} ms`,
      }
    : {
        label: "Latency",
        value: ms,
        step: 10,
        format: (value) => `${(value / 1_000).toFixed(2)} s`,
      }
}

function dollarFigure(label: string, value: number, places: number): Figure {
  return {
    label,
    value,
    step: 10 ** -places,
    format: (shown) => formatDollars(shown, places),
  }
}

/**
 * A figure counting up to its value (`countUp.ts`). Assistive technology
 * reads the final value only; the ticking digits are hidden from it. The
 * final string holds the width, so the cell never moves as digits change.
 */
function Counted({ figure }: { figure: Figure }) {
  const shown = useCountUp(figure.value, figure.step)
  const final = figure.format(figure.value)
  return (
    <>
      <span className="sr-only">{final}</span>
      <span aria-hidden className="inline-grid">
        <span className="invisible [grid-area:1/1]">{final}</span>
        <span className="[grid-area:1/1]">
          <Ink>{figure.format(shown)}</Ink>
        </span>
      </span>
    </>
  )
}

/**
 * The first request, landed, and where to go from it, on one screen. The
 * command the person ran becomes its receipt: in the same place and at the
 * same width, with a teal rule, which model answered and when, and what it
 * took. It arrives tinted; once the win has had the screen to itself the tint
 * goes and the next steps come up (`landingPhase.ts`, `firstRun.css`). The
 * gateway keeps no model output, so the reply itself is not shown.
 */
export function LandedStep({
  workspaceName,
  landed = "Your first request",
  attempt,
  next,
  isElsewhere = false,
  onOpen,
  title,
  sentence,
  openLabel = "Open Otari",
}: {
  workspaceName: string | undefined
  /** What arrived, as the sentence names it: the agent's hello or the first call. */
  landed?: string
  attempt: Attempt | undefined
  next: readonly NextStep[]
  /**
   * Seen on a phone left open while the request came from a computer: the
   * next steps are the computer's, so only the way into the app is offered.
   */
  isElsewhere?: boolean
  onOpen: () => void
  /** A journey's own heading and sentence, in place of "It worked" and where it landed. */
  title?: string
  sentence?: ReactNode
  openLabel?: string
}) {
  const { phase, animates } = useLandingPhaseValue()
  const cost = attempt?.cost_usd ?? undefined
  const places = sharedPlaces([cost ?? 0])
  const figures: Figure[] = [
    ...(attempt?.latency_ms != null ? [latencyFigure(attempt.latency_ms)] : []),
    ...(cost !== undefined ? [dollarFigure("Cost", cost, places)] : []),
  ]
  const received = receivedWhen(attempt?.occurred_at)
  const isArriving = phase === "arrival"

  return (
    <div
      className="first-run-landed flex w-full flex-col items-center"
      data-phase={phase}
      data-settles={animates ? "" : undefined}
    >
      <span className="bg-success-subtle mb-3 flex size-10 items-center justify-center">
        <FiCheck aria-hidden className="text-success size-5" />
      </span>
      <StepHead
        isLarge
        title={
          title ?? (isElsewhere ? "It worked on your computer" : "It worked")
        }
        sentence={
          sentence ?? (
            <>
              {landed} landed
              {workspaceName ? (
                <>
                  {" "}
                  in{" "}
                  <span className="text-foreground font-semibold">
                    {workspaceName}
                  </span>
                </>
              ) : null}
              .{isElsewhere ? " Setup is done." : null}
            </>
          )
        }
      />
      <div className="flex w-full flex-col items-center gap-6 pt-8">
        {/* The receipt: the command panel's place and width. */}
        <section
          aria-label="The request"
          className="first-run-receipt border-border-strong border-t-accent bg-surface relative w-full border border-t-2 md:w-[40rem]"
        >
          <span
            aria-hidden
            className="first-run-tint bg-primary-subtle pointer-events-none absolute inset-0"
          />
          <div className="border-border relative flex items-baseline justify-between gap-4 border-b px-4 py-3.5 md:px-6 md:py-4">
            {attempt?.model ? (
              <div className="flex min-w-0 items-baseline gap-4">
                <span className="text-mono-overline text-subtle shrink-0">
                  Model
                </span>
                <span className="text-mono-caption text-foreground min-w-0 break-all">
                  {attempt.model}
                </span>
              </div>
            ) : (
              <span />
            )}
            {received ? (
              <span className="text-mono-caption text-subtle shrink-0">
                {received}
              </span>
            ) : null}
          </div>
          {figures.length > 0 ? (
            <dl className="relative flex flex-wrap">
              {figures.map((figure, index) => (
                <div
                  key={figure.label}
                  className={`flex min-w-0 flex-1 basis-0 flex-col gap-1.5 px-4 pt-3.5 pb-4 md:px-5 md:pt-[1.125rem] md:pb-[1.375rem] ${index > 0 ? "border-border border-l" : ""}`}
                >
                  <dt className="text-mono-overline text-subtle">
                    {figure.label}
                  </dt>
                  <dd className="text-mono-title md:text-mono-figure text-foreground leading-[1.75rem] tabular-nums md:leading-[2.25rem]">
                    <Counted figure={figure} />
                  </dd>
                </div>
              ))}
            </dl>
          ) : null}
        </section>
        {/* Held in place while the win has the screen, so nothing moves when
            they arrive; out of reach until they are seen. */}
        <div
          className="flex w-full flex-col items-center gap-6"
          inert={isArriving}
        >
          {/* Each cell carries its own edges, overlapping its neighbour's, so a
              cell not there yet leaves no empty frame behind. */}
          <ul
            hidden={isElsewhere}
            className="otari-actions flex w-full flex-col md:w-[40rem] md:flex-row"
          >
            {next.map((cell, index) => (
              <li
                key={cell.title}
                className={`first-run-next border-border-strong flex min-w-0 flex-1 border-y md:border ${index > 0 ? "-mt-px md:mt-0 md:-ml-px" : ""}`}
                style={{ "--i": index } as CSSProperties}
              >
                <Button
                  variant="ghost"
                  onPress={cell.onPress}
                  className="hover:bg-surface-alt flex h-auto min-h-11 w-full items-center justify-start gap-4 px-0 py-4 text-left whitespace-normal md:flex-col md:items-start md:gap-3 md:px-5 md:py-[1.125rem]"
                >
                  <span className="text-subtle shrink-0" aria-hidden>
                    {cell.icon}
                  </span>
                  <span className="flex min-w-0 flex-1 flex-col gap-1">
                    <span className="text-emphasis">{cell.title}</span>
                    <span className="text-caption text-subtle">
                      {cell.body}
                    </span>
                  </span>
                  <FiChevronRight
                    aria-hidden
                    className="text-subtle size-4 shrink-0 md:hidden"
                  />
                </Button>
              </li>
            ))}
          </ul>
          <div
            className="first-run-next w-full md:w-80"
            style={{ "--i": isElsewhere ? 0 : next.length } as CSSProperties}
          >
            <Button
              variant="primary"
              size="lg"
              onPress={onOpen}
              className="w-full"
            >
              {openLabel}
            </Button>
          </div>
        </div>
      </div>
    </div>
  )
}
