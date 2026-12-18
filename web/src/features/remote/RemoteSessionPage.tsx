import { useState } from "react"

import type { RemoteSessionMode, RemoteSessionState } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ConfirmButton } from "@/design-system/actions/ConfirmButton"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { Select } from "@/design-system/forms/Select"
import { Dot } from "@/design-system/indicators/Dot"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { ApiError } from "@/shared/api/client"
import {
  newCommandId,
  useRemoteEvents,
  useRemoteRunners,
  useRemoteSession,
  useSendRemoteCommand,
} from "@/shared/api/remote"
import { BackLink } from "@/shared/components/BackLink"
import { SessionComposer } from "./SessionComposer"
import {
  isReviewAnswered,
  MODE_DESCRIPTIONS,
  MODE_LABELS,
  runningTurnOf,
  STATE_DOTS,
  STATE_LABELS,
  transcriptOf,
} from "./sessionEvents"
import { Transcript } from "./Transcript"
import { useFollowSession } from "./useFollowSession"

const IDLE = new Set<RemoteSessionState>(["created", "ready"])
const ENDED = new Set<RemoteSessionState>(["failed", "closed"])
const UNAVAILABLE: Partial<Record<RemoteSessionState, string>> = {
  waiting_approval: "Approve or deny the waiting tool call",
  unknown: "The runner stopped reporting",
}
const MODES: readonly RemoteSessionMode[] = ["approval", "plan", "auto"]

export function RemoteSessionPage({ sessionId }: { sessionId: string }) {
  const session = useRemoteSession(sessionId)
  const events = useRemoteEvents(sessionId)
  const runners = useRemoteRunners()
  const message = useSendRemoteCommand(sessionId)
  const control = useSendRemoteCommand(sessionId)
  const decision = useSendRemoteCommand(sessionId)
  const modeSwitch = useSendRemoteCommand(sessionId)
  const review = useSendRemoteCommand(sessionId)
  const [draft, setDraft] = useState("")
  const [reviewId, setReviewId] = useState<string>()
  const list = events.data ?? []
  const entries = transcriptOf(list)
  const isClosed = list.at(-1)?.type === "session.closed"
  useFollowSession(sessionId, events.isSuccess && !isClosed)

  const back = <BackLink to="/remote" label="Remote" />
  if (session.error instanceof ApiError && session.error.status === 404) {
    return (
      <div className="flex flex-col gap-6 pb-10">
        {back}
        <PageIntro
          title="Session not found"
          detail="It may have been removed, or it is not one of yours."
        />
      </div>
    )
  }

  const data = session.data
  const runner = runners.data?.find((one) => one.id === data?.runner_id)
  const agent = runner?.agents.find((one) => one.agent === data?.agent)
  const runningTurn = runningTurnOf(list)
  const isTurnRunning = runningTurn !== undefined
  const canSend =
    data !== undefined &&
    IDLE.has(data.state) &&
    !isTurnRunning &&
    !message.isPending
  const hint = data ? UNAVAILABLE[data.state] : undefined

  const send = () => {
    message.mutate(
      { kind: "message", command_id: newCommandId(), text: draft.trim() },
      { onSuccess: () => setDraft("") },
    )
  }
  const interrupt = () =>
    control.mutate({ kind: "interrupt", command_id: newCommandId() })
  const close = () =>
    control.mutate({ kind: "close", command_id: newCommandId() })
  const decide = (approvalId: string, isApproved: boolean) =>
    decision.mutate({
      kind: isApproved ? "approve" : "deny",
      command_id: newCommandId(),
      approval_id: approvalId,
    })
  const switchMode = (value: string) => {
    const mode = MODES.find((one) => one === value)
    if (mode) {
      modeSwitch.mutate({ kind: "set_mode", command_id: newCommandId(), mode })
    }
  }
  const askForReview = () => {
    const commandId = newCommandId()
    setReviewId(commandId)
    review.mutate(
      { kind: "review", command_id: commandId },
      { onError: () => setReviewId(undefined) },
    )
  }
  const isReviewing =
    reviewId !== undefined && !isReviewAnswered(list, reviewId)
  const isOpen = data !== undefined && !ENDED.has(data.state) && !isClosed
  return (
    <div className="flex flex-col gap-6 pb-10">
      {back}
      <PageIntro
        title={data?.project_id ?? "Session"}
        detail={
          data ? (
            <span className="flex flex-wrap items-center gap-x-2">
              <span>
                {data.model ? `${data.agent} · ${data.model}` : data.agent}
                {` on ${runner?.label ?? data.runner_id}`}
              </span>
              <span aria-hidden>·</span>
              <span className="flex items-center gap-2">
                <Dot className={STATE_DOTS[data.state]} />
                {STATE_LABELS[data.state]}
              </span>
            </span>
          ) : null
        }
        action={
          data && data.state !== "closed" ? (
            <div className="flex flex-wrap gap-2">
              {isOpen ? (
                <Button
                  size="sm"
                  onPress={askForReview}
                  isPending={isReviewing}
                >
                  Review changes
                </Button>
              ) : null}
              <ConfirmButton
                confirmLabel="Close session"
                onConfirm={close}
                isPending={control.isPending}
              >
                Close session
              </ConfirmButton>
            </div>
          ) : null
        }
      />
      <ErrorBanner
        error={
          session.error ??
          events.error ??
          message.error ??
          control.error ??
          decision.error ??
          modeSwitch.error ??
          review.error
        }
      />
      {isOpen && agent?.capabilities.approvals ? (
        <Select
          className="max-w-xs"
          label="Mode"
          value={data.mode}
          onChange={switchMode}
          isDisabled={modeSwitch.isPending}
          options={MODES.map((mode) => ({
            value: mode,
            label: MODE_LABELS[mode],
            description: MODE_DESCRIPTIONS[mode],
          }))}
        />
      ) : null}
      {events.isPending ? (
        <PageLoading label="Loading the session…" />
      ) : events.data ? (
        <Transcript
          entries={entries}
          onDecide={isOpen ? decide : undefined}
          isDeciding={decision.isPending}
        />
      ) : null}
      {isOpen ? (
        <SessionComposer
          draft={draft}
          onDraftChange={setDraft}
          onSend={send}
          onInterrupt={interrupt}
          canSend={canSend}
          isTurnRunning={isTurnRunning}
          canInterrupt={
            agent?.capabilities.interrupt !== false && !control.isPending
          }
          hint={hint}
        />
      ) : null}
    </div>
  )
}
