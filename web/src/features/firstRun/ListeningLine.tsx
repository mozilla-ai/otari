import type { SetupFailure } from "@/features/onboarding/setupFailureCopy"
import { LANDING_SOURCE } from "@/features/onboarding/setupTransition"
import { clock } from "./listening"

/** What to check once the wait has gone on, and why the last request failed. */
export function ListeningHelp({
  isStill,
  failure,
  checks,
}: {
  isStill: boolean
  failure: SetupFailure | undefined
  checks: readonly string[]
}) {
  return (
    <>
      {failure ? (
        <p className="text-caption text-danger pl-6">{failure.cause}</p>
      ) : null}
      {isStill ? (
        <ol className="flex flex-col pl-6">
          {checks.map((check, index) => (
            <li
              key={check}
              className="border-border flex items-baseline gap-3 border-t py-1.5 last:border-b"
            >
              <span className="text-mono-micro text-subtle w-4 shrink-0">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span className="text-caption">{check}</span>
            </li>
          ))}
        </ol>
      ) : null}
    </>
  )
}

/**
 * The line that says what the page is waiting for, with a mark that breathes
 * while it listens and slows once the wait has gone on. `subject` names the
 * tool the person is setting up; without one the line says a request, which is
 * what the code path waits for. The checks appear once the wait has gone on
 * long enough to need them.
 *
 * `panel` draws the line alone as the last row of a code panel, on its dark
 * surface; the caller puts `ListeningHelp` under the panel.
 */
export function ListeningLine({
  subject,
  suffix,
  copiedAt,
  elapsed,
  isStill,
  failure,
  checks,
  placement = "page",
}: {
  /** What the request is expected from, such as "OpenCode"; none means any request. */
  subject?: string
  /** The key's ending, when the page knows which key it is waiting on. */
  suffix: string | undefined
  /** When the last copy landed, which starts the wait. */
  copiedAt: number | undefined
  elapsed: number
  isStill: boolean
  /** The last request's failure, while none has succeeded. */
  failure: SetupFailure | undefined
  checks: readonly string[]
  placement?: "page" | "panel"
}) {
  const isPanel = placement === "panel"
  const isWaiting = copiedAt !== undefined
  const line = (
    // Where the landing's wave rises from (`PageFrame`).
    <div
      className={
        isPanel
          ? "border-code-border bg-code-control flex min-h-8 items-center gap-2.5 border-t px-4 py-1.5"
          : "flex items-center gap-2.5"
      }
      {...{ [LANDING_SOURCE]: "" }}
    >
      {/* One box in every state, so the line beside it never moves: the
          tint appears and breathes once the wait starts. */}
      <span
        className="relative flex size-3.5 shrink-0 items-center justify-center"
        aria-hidden
      >
        <span
          className="first-run-listen bg-primary-subtle absolute inset-0"
          data-state={
            copiedAt === undefined ? "idle" : isStill ? "waiting" : "listening"
          }
        />
        <span className="bg-accent relative size-1.5" />
      </span>
      {/* Announced when it changes; the clock beside it is not. */}
      <p
        aria-live="polite"
        className={`text-caption min-w-0 flex-1 ${
          isPanel
            ? isWaiting
              ? "text-code-foreground font-semibold"
              : "text-code-foreground/75"
            : isWaiting
              ? "text-foreground font-semibold"
              : "text-subtle"
        }`}
      >
        {subject
          ? isStill
            ? `Nothing yet from ${subject} on`
            : `Listening for ${subject} on`
          : isStill
            ? "Nothing yet from"
            : "Listening for a request with"}{" "}
        {suffix ? (
          <>
            the key ending <span className="font-mono">••{suffix}</span>
          </>
        ) : (
          "your key"
        )}
      </p>
      {isWaiting ? (
        <span
          className={`text-mono-caption tabular-nums ${isPanel ? "text-code-foreground/60" : "text-subtle"}`}
        >
          {clock(elapsed)}
        </span>
      ) : null}
    </div>
  )
  if (isPanel) return line
  return (
    <div className="flex w-full flex-col gap-3.5 pt-1 md:w-[40rem]">
      {line}
      <ListeningHelp isStill={isStill} failure={failure} checks={checks} />
    </div>
  )
}
