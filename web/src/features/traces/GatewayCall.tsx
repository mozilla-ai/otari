import type { ReactNode } from "react"

import { Skeleton } from "@/design-system/feedback/Skeleton"
import { RequestDetail } from "@/features/activity/RequestDetail"
import { RequestLogLink } from "@/features/activity/RequestLogLink"
import { useRequestGroups } from "@/shared/api/usage"
import { FailureBlock } from "./FailureBlock"
import { classifyFailure, type FailureFacts } from "./failure"

/**
 * A gateway LLM call as the request log records it: the call's usage row,
 * read through its request group, in full. Where that row cannot be read (the
 * caller's usage scope does not reach it, or it is gone), the span's own
 * summary stands in, with a link to look for the row on the log.
 */
export function GatewayCall({
  attemptId,
  requestGroupId,
  startMs,
  endMs,
  summary,
  failure,
}: {
  /** What the span recorded of why the call failed, when it did. */
  failure?: FailureFacts
  /** The call's span id, which is its usage row's id. */
  attemptId: string
  requestGroupId: string
  /** When the call started and ended, in epoch milliseconds. */
  startMs: number
  endMs: number
  /** What the span says of itself, shown when the row cannot be read. */
  summary: ReactNode
}) {
  const group = useRequestGroups([requestGroupId])
  if (group.isPending && !group.data) {
    return <Skeleton className="h-24 w-full" ariaLabel="Loading the request" />
  }
  const entry = group.data?.find((row) => row.id === attemptId)
  // The usage row is the record: where it was read, its status, code and cost win.
  const facts = failure
    ? entry
      ? {
          ...failure,
          statusCode: entry.status_code ?? failure.statusCode,
          errorCode: entry.error_code ?? failure.errorCode,
          errorReason: entry.error_reason ?? failure.errorReason,
          cost: entry.cost,
        }
      : failure
    : undefined
  const block = facts ? (
    <FailureBlock
      failure={classifyFailure(facts, !!entry?.error_message)}
      facts={facts}
      message={entry ? (entry.error_message ?? "") : null}
    />
  ) : null
  if (entry)
    return (
      <>
        {block}
        <RequestDetail entry={entry} isInset={false} isErrorShown={!block} />
      </>
    )
  return (
    <>
      {block}
      <div className="flex">
        <RequestLogLink requestId={attemptId} startMs={startMs} endMs={endMs} />
      </div>
      {summary}
    </>
  )
}
