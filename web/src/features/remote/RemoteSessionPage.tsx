import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { Dot } from "@/design-system/indicators/Dot"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { ApiError } from "@/shared/api/client"
import {
  useRemoteEvents,
  useRemoteRunners,
  useRemoteSession,
} from "@/shared/api/remote"
import { BackLink } from "@/shared/components/BackLink"
import { STATE_DOTS, STATE_LABELS, transcriptOf } from "./sessionEvents"
import { Transcript } from "./Transcript"

export function RemoteSessionPage({ sessionId }: { sessionId: string }) {
  const session = useRemoteSession(sessionId)
  const events = useRemoteEvents(sessionId)
  const runners = useRemoteRunners()
  const entries = transcriptOf(events.data ?? [])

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
      />
      <ErrorBanner error={session.error ?? events.error} />
      {events.isPending ? (
        <PageLoading label="Loading the session…" />
      ) : events.data ? (
        <Transcript entries={entries} />
      ) : null}
    </div>
  )
}
