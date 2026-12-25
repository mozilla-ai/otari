import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { Collection } from "@/design-system/layout/Collection"
import {
  SettingsBlock,
  SettingsGroup,
} from "@/design-system/layout/SettingsGroup"
import { useBreakGlassLog } from "@/shared/api/traces"
import { formatDateTime } from "@/shared/helpers/format"

/**
 * Every break-glass opening an owner of the organization made, for the other owners to see.
 *
 * The point of recording an opening is that someone else can read the record,
 * so it is on the page owners already use rather than behind a request.
 */
export function BreakGlassLog() {
  const log = useBreakGlassLog()
  // Offset pages over a log that grows at its head, so an opening can appear on two; each is listed once.
  const items = [
    ...new Map(
      (log.data?.pages ?? [])
        .flatMap((page) => page.items ?? [])
        .map((read) => [read.id, read]),
    ).values(),
  ]

  return (
    <SettingsGroup title="Break-glass openings">
      {log.error ? (
        <SettingsBlock>
          <ErrorBanner error={log.error} />
        </SettingsBlock>
      ) : null}
      {log.isError && !log.data ? null : log.isPending && !log.data ? (
        <SettingsBlock>
          {/* The height of the one line an empty log shows, which is the usual answer. */}
          <Skeleton
            className="h-5 w-2/3"
            ariaLabel="Loading the break-glass openings"
          />
        </SettingsBlock>
      ) : items.length === 0 ? (
        <SettingsBlock>
          <p className="text-caption">
            No owner has opened a session's content by break-glass.
          </p>
        </SettingsBlock>
      ) : (
        <Collection as="ul" label="Break-glass openings">
          {items.map((read) => (
            <li key={read.id} className="otari-gutter flex flex-col gap-1 py-3">
              <span className="text-body">
                {read.reader_email} opened session {read.trace_id} on{" "}
                {formatDateTime(read.read_at)}
              </span>
              <span className="text-caption">“{read.reason}”</span>
              {read.session_user_id ? (
                // As an id rather than in the sentence: the record carries no
                // email for the session's own user, and a bare user id reads
                // as a mistake where a name belongs.
                <span className="text-mono-caption text-subtle">
                  Session of {read.session_user_id}
                </span>
              ) : null}
            </li>
          ))}
        </Collection>
      )}
      {log.hasNextPage ? (
        <SettingsBlock>
          <Button
            variant="ghost"
            className="min-h-11 self-start md:min-h-9"
            onPress={() => void log.fetchNextPage()}
            isDisabled={log.isFetchingNextPage}
          >
            Show older openings
          </Button>
        </SettingsBlock>
      ) : null}
    </SettingsGroup>
  )
}
