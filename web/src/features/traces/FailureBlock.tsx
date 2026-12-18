import { useId } from "react"

import { Button } from "@/design-system/actions/Button"

import { type AgentContext, errorPrompt } from "./agentPrompt"
import { CopyForAgent } from "./CopyForAgent"
import type { Failure, FailureAction, FailureFacts } from "./failure"
import { adviceFor } from "./failure"
import { ProviderMessage } from "./ProviderMessage"
import { useRouteLink } from "./useRouteLink"

const MARK: Record<string, string> = {
  danger: "text-danger",
  warning: "text-warning",
  neutral: "text-muted",
}

// Where an action points, if this build has the page: billing is the edition's.
const ACTION_PATH: Record<FailureAction["to"], string> = {
  billing: "/organization/billing",
  routing: "/routing",
}

// Why one gateway call failed: Otari's class, origin and code from its own
// records, its sentence, one next step (the error catalog's where an entry
// matches the provider's message), and the provider's text behind a disclosure.
export function FailureBlock({
  context,
  failure,
  facts,
  message,
}: {
  context?: AgentContext
  failure: Failure
  facts: FailureFacts
  /** The stored error text; null when the usage row could not be read. */
  message: string | null
}) {
  const headingId = useId()
  const advice = adviceFor(failure, facts, message ?? "")
  const action = failure.action
  const openAction = useRouteLink(action ? ACTION_PATH[action.to] : "")
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <div className="flex flex-col gap-1">
        <div className="grid grid-cols-[1rem_minmax(0,1fr)] items-baseline gap-x-1">
          <span
            aria-hidden="true"
            className={`${MARK[failure.tone] ?? "text-danger"} text-sm leading-none`}
          >
            ■
          </span>
          <h3
            id={headingId}
            className="flex flex-col gap-x-2 text-title md:flex-row md:flex-wrap md:items-baseline"
          >
            <span className="break-words">{failure.title}</span>
            <span className="text-caption">{failure.origin}</span>
          </h3>
        </div>
        <p className="pl-5 text-mono-caption break-words text-subtle">
          {failure.code}
        </p>
      </div>
      <p className="text-body">
        {failure.copy}
        {failure.charge ? ` ${failure.charge}` : ""}
      </p>
      {advice.explanation ? (
        <p className="text-body">{advice.explanation}</p>
      ) : null}
      {advice.next ? (
        <p className="text-body">
          <span className="text-muted">
            {failure.isRecovered ? "To avoid it next time: " : "Next step: "}
          </span>
          {advice.next}
        </p>
      ) : null}
      <div className="flex flex-wrap items-center gap-2">
        <CopyForAgent text={errorPrompt(facts, message, context)} />
        {action?.to === "billing" && openAction ? (
          <Button
            size="sm"
            variant="primary"
            className="self-start"
            onPress={openAction}
          >
            {action.label}
          </Button>
        ) : null}
        {action?.to === "routing" && openAction ? (
          <button
            type="button"
            onClick={openAction}
            className="min-h-10 self-start rounded text-caption text-foreground underline outline-none focus-visible:otari-focus-ring pointer-coarse:min-h-11"
          >
            {action.label}
          </button>
        ) : null}
      </div>
      {message !== null &&
      (message ||
        (failure.kind !== "disconnected" && failure.kind !== "not_sent")) ? (
        <ProviderMessage
          source={failure.isOtariRefusal ? null : failure.source}
          message={message}
          isOpen={failure.isMessageOpen}
        />
      ) : null}
    </section>
  )
}
