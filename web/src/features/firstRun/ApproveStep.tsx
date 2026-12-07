import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { QuietAction } from "./QuietAction"
import { StepHead } from "./StepHead"

/** Whole minutes, rounded up, so the last of them reads "1 min left" until it is gone. */
export function minutesLeft(seconds: number | undefined): string | undefined {
  if (seconds === undefined) return undefined
  const minutes = Math.ceil(seconds / 60)
  return minutes <= 0 ? "Expiring" : `${minutes} min left`
}

const STEPS = [
  "otari.ai opens in a new tab. Create an account there, or sign in.",
  "Check that otari.ai shows the code this window shows.",
  "Approve. This window finishes on its own.",
]

/**
 * The code to approve on otari.ai, and the wait. The gateway asks otari.ai
 * and stores the key itself, so this only shows the code, the link to open and
 * the way to stop waiting.
 */
export function ApproveStep({
  userCode,
  link,
  secondsLeft,
  error,
  isCancelling,
  onCancel,
}: {
  userCode: string | undefined
  /** The approval page, or empty when the gateway gave none to open. */
  link: string
  secondsLeft: number | undefined
  error: unknown
  isCancelling: boolean
  onCancel: () => void
}) {
  const left = minutesLeft(secondsLeft)
  return (
    <>
      <StepHead title="Approve this gateway on otari.ai" />
      <div className="flex w-full flex-col items-center gap-4 pt-8">
        <section
          aria-label="Your code"
          className="border-border-strong bg-surface flex w-full flex-col gap-3 border p-4 md:w-[40rem] md:p-6"
        >
          <div className="flex items-baseline justify-between gap-4">
            <span className="text-mono-overline text-subtle">Your code</span>
            {left ? (
              <span className="text-mono-caption text-subtle tabular-nums">
                {left}
              </span>
            ) : null}
          </div>
          <p className="text-mono-figure text-foreground tracking-[0.06em]">
            {userCode}
          </p>
          <ol className="flex flex-col gap-2 pt-1">
            {STEPS.map((step, index) => (
              <li key={step} className="flex items-center gap-3">
                <span
                  aria-hidden
                  className="bg-primary-subtle text-mono-micro text-primary-subtle-foreground flex size-[1.125rem] shrink-0 items-center justify-center"
                >
                  {index + 1}
                </span>
                <span className="text-caption text-pretty">{step}</span>
              </li>
            ))}
          </ol>
          {link ? (
            <a
              href={link}
              target="_blank"
              rel="noreferrer"
              className="text-caption text-emphasis text-link hover:text-link-hover -my-2 inline-flex min-h-11 w-fit items-center md:min-h-9"
            >
              Reopen otari.ai
            </a>
          ) : null}
        </section>
        <p
          role="status"
          className="text-caption text-emphasis flex w-full items-center gap-2.5 pt-1 md:w-[40rem]"
        >
          <span
            aria-hidden
            className="bg-primary-subtle flex size-3.5 shrink-0 items-center justify-center"
          >
            <span className="bg-accent size-1.5" />
          </span>
          Awaiting approval
        </p>
        <ErrorBanner error={error} />
        <div className="pt-4">
          <QuietAction onPress={onCancel} isPending={isCancelling}>
            Cancel
          </QuietAction>
        </div>
      </div>
    </>
  )
}
