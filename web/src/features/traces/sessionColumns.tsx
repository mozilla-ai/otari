/**
 * The Sessions table's columns, in a module of their own so a person's page
 * can draw the same table without loading the Sessions page and the session
 * peek it carries.
 */

import type { TraceListItem } from "@/client"
import type { DataTableColumn } from "@/design-system/data/DataTable"
import { useIsMobile } from "@/design-system/hooks/useIsMobile"
import { Chip } from "@/design-system/indicators/Chip"
import { Tooltip } from "@/design-system/overlays/Tooltip"
import { MemberAvatar } from "@/features/account/avatar/MemberAvatar"
import { TeeMarker } from "@/features/activity/TeeMarker"
import { memberLabel } from "@/features/organization/roles"
import { ExtraCost } from "@/features/traces/ExtraCost"
import {
  formatDuration,
  formatTraceTimestamp,
  plural,
} from "@/features/traces/format"
import { SessionErrors } from "@/features/traces/SessionErrors"
import { SessionModels } from "@/features/traces/SessionModels"
import {
  sessionDurationMs,
  sessionName,
  shortId,
  traceKind,
} from "@/features/traces/traceModel"
import { useOrganizationMembers } from "@/shared/api/organizations"
import { HarnessMark } from "@/shared/components/marks/BrandMark"
import { formatMoney, formatNumber } from "@/shared/helpers/format"

const EMPTY = <span className="text-subtle">—</span>

/**
 * Who a session ran for. A row in the table shows their avatar and names them
 * on hover or focus; a phone's card has the room, and no hover, so it names
 * them beside it. An id with no member behind it (a service account, someone
 * who left) stays the id, which is all there is to say.
 */
function SessionUser({ userId }: { userId: string }) {
  const members = useOrganizationMembers()
  const isMobile = useIsMobile()
  const member = (members.data ?? []).find(
    (one) => one.attribution_user_id === userId || one.user_id === userId,
  )
  if (!member) {
    if (isMobile) {
      return <span className="text-mono-caption text-muted">{userId}</span>
    }
    return (
      <Tooltip content={userId} delay={0}>
        <span className="block max-w-10 truncate text-mono-caption text-muted hover:text-foreground">
          {userId}
        </span>
      </Tooltip>
    )
  }
  const name = memberLabel(member)
  const avatar = (
    <MemberAvatar
      userId={member.user_id ?? undefined}
      face={member.avatar_face}
      isCompact
    />
  )
  if (isMobile) {
    return (
      <span className="flex min-w-0 items-center gap-2">
        {avatar}
        <span className="truncate text-body">{name}</span>
      </span>
    )
  }
  return (
    <Tooltip content={name} delay={0}>
      <span className="flex w-fit items-center rounded-sm hover:shadow-[0_0_0_1px_var(--row-ground,var(--color-background)),0_0_0_3px_var(--color-foreground)]">
        {avatar}
        <span className="sr-only">{name}</span>
      </span>
    </Tooltip>
  )
}

/** The Sessions table, and a person's sessions (`features/people/PersonSessions.tsx`). */
export function columns(
  peekId: string,
  withMarks: boolean,
  showUser = true,
): DataTableColumn<TraceListItem>[] {
  return [
    {
      id: "last_activity",
      allowsSorting: true,
      header: "Last activity",
      cell: (session) => (
        <span className="text-mono-caption whitespace-nowrap text-muted">
          {formatTraceTimestamp(session.last_activity_at)}
        </span>
      ),
    },
    {
      id: "name",
      header: "Name",
      isRowHeader: true,
      cell: (session) => (
        <span className="flex min-w-0 items-center gap-2 md:max-w-64">
          {withMarks ? (
            <HarnessMark
              harness={session.harness}
              language={session.client_language}
            />
          ) : null}
          <span className="truncate text-body">{sessionName(session)}</span>
          <span className="shrink-0 text-mono-caption whitespace-nowrap text-subtle">
            {shortId(session.trace_id)}
          </span>
          {session.private ? <TeeMarker /> : null}
          {session.trace_id === peekId ? (
            <span className="sr-only">, open</span>
          ) : null}
        </span>
      ),
    },
    // Cost and errors come straight after the name, so a laptop shows them without scrolling.
    {
      id: "cost",
      allowsSorting: true,
      header: "Total cost",
      align: "end",
      cell: (session) =>
        session.cost || session.unpriced_count ? (
          <span className="flex items-baseline justify-end gap-1.5 whitespace-nowrap">
            <span className="flex flex-col items-end text-mono-caption">
              {session.cost ? formatMoney(session.cost) : null}
              {session.unpriced_count ? (
                <span className="text-subtle">
                  {formatNumber(session.unpriced_count)} unpriced
                </span>
              ) : null}
            </span>
            {session.routing_extra_cost > 0 ? (
              <ExtraCost
                value={session.routing_extra_cost}
                firstChoice={null}
              />
            ) : null}
          </span>
        ) : (
          EMPTY
        ),
    },
    {
      // The id stays "levels": the sort and saved views name it.
      id: "levels",
      allowsSorting: true,
      header: "Errors",
      cell: (session) =>
        session.error_count ||
        session.errors?.length ||
        session.fallback_count ||
        session.pinned_count ||
        session.routed_count ? (
          <span className="flex flex-wrap gap-1">
            {session.error_count || session.errors?.length ? (
              <SessionErrors session={session} />
            ) : null}
            {session.fallback_count ? (
              <Chip tone="warning">
                {plural(session.fallback_count, "fallback")}
              </Chip>
            ) : null}
            {session.pinned_count ? (
              <Chip tone="info">{session.pinned_count} pinned</Chip>
            ) : null}
            {session.routed_count ? (
              <Chip tone="info">{session.routed_count} routed</Chip>
            ) : null}
          </span>
        ) : (
          EMPTY
        ),
    },
    {
      id: "model",
      header: "Model",
      cell: (session) => <SessionModels models={session.models} />,
    },
    ...(showUser
      ? [
          {
            id: "user",
            header: "User",
            cell: (session: TraceListItem) =>
              session.user_id ? (
                <SessionUser userId={session.user_id} />
              ) : (
                EMPTY
              ),
          },
        ]
      : []),
    {
      id: "latency",
      allowsSorting: true,
      header: "Latency",
      align: "end",
      cell: (session) => (
        <span className="text-mono-caption">
          {formatDuration(sessionDurationMs(session))}
        </span>
      ),
    },
    {
      id: "tokens",
      allowsSorting: true,
      header: "Tokens",
      align: "end",
      cell: (session) =>
        session.input_tokens || session.output_tokens ? (
          <span className="text-mono-caption whitespace-nowrap">
            {formatNumber(session.input_tokens)} →{" "}
            {formatNumber(session.output_tokens)} (Σ{" "}
            {formatNumber(session.input_tokens + session.output_tokens)})
          </span>
        ) : (
          EMPTY
        ),
    },
    {
      id: "spans",
      allowsSorting: true,
      header: "Spans",
      description: "Recorded spans in this session.",
      align: "end",
      cell: (session) => (
        <span className="text-mono-caption">
          {formatNumber(session.span_count)}
        </span>
      ),
    },
    {
      id: "tags",
      header: "Tags",
      cell: (session) => <Chip>{traceKind(session)}</Chip>,
    },
  ]
}
