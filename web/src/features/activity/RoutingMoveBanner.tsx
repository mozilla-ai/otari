import { Link } from "@tanstack/react-router"
import { FiAlertTriangle, FiInfo } from "react-icons/fi"

import type { UsageEntry } from "@/client"
import { useRequestGroups } from "@/shared/api/usage"
import {
  attemptLinkLabel,
  describeMoveBanner,
  findFailedAttempt,
} from "./routingMove"

// Either side of the attempt, so the log's first page holds its row.
const PAD_MS = 60_000

// Why a served request is not on its first choice. The failure clause and its
// link need the failed attempt's own row, so both wait for the group lookup and
// are left out when it never answers.
export function RoutingMoveBanner({ entry }: { entry: UsageEntry }) {
  const groupId = entry.request_group_id
  const group = useRequestGroups(groupId ? [groupId] : [])
  const failed =
    entry.routing_move === "fallback"
      ? findFailedAttempt(entry, group.data ?? [])
      : undefined
  const banner = describeMoveBanner(entry, failed)
  if (!banner) return null
  const at = failed ? Date.parse(failed.timestamp) : Number.NaN
  const Icon = banner.tone === "warning" ? FiAlertTriangle : FiInfo
  return (
    <div
      className={`flex items-start gap-3 px-4 py-3 ${
        banner.tone === "warning" ? "bg-warning-subtle" : "bg-info-subtle"
      }`}
    >
      <Icon
        aria-hidden="true"
        className={`mt-0.5 size-4 shrink-0 ${
          banner.tone === "warning" ? "text-warning" : "text-info"
        }`}
      />
      <div className="flex min-w-0 flex-col gap-1 text-sm text-foreground">
        <span className="text-emphasis">{banner.title}</span>
        <p className="max-w-prose">{banner.body}</p>
        {failed && !Number.isNaN(at) ? (
          <Link
            to="/requests"
            search={{
              request: failed.id,
              start_date: new Date(at - PAD_MS).toISOString(),
              end_date: new Date(at + PAD_MS).toISOString(),
            }}
            className="self-start text-link underline max-sm:inline-flex max-sm:min-h-11 max-sm:items-center"
          >
            {attemptLinkLabel(entry, failed)}
          </Link>
        ) : null}
      </div>
    </div>
  )
}
