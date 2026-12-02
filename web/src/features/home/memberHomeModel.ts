/**
 * What a member's or viewer's Home says, as pure functions over what the page
 * read: the limit figure and the Needs attention band. Every input is a read
 * the server gives anyone in the organization; nothing here needs an owner's.
 */

import type {
  ApiKey,
  OrganizationMember,
  OwnSpendCeiling,
  WorkspaceBudgetDefault,
} from "@/client"
import {
  type AttentionInput,
  type AttentionState,
  countedFailures,
  readsOf,
} from "@/features/home/attention"
import { keyState } from "@/features/keys/keyList"
import {
  type AppliedLimit,
  limitsOnPerson,
  resetEndedPeriods,
  usedShare,
} from "@/features/spend/limits"
import { formatNumber, formatPct, formatUsd } from "@/shared/helpers/format"

const DAY_MS = 86_400_000
/** How far ahead a key's expiry is worth saying, and how long after. */
const EXPIRY_DAYS = 7

/**
 * The limit on the caller in a team, read from the ceilings on themselves: the
 * one on their membership of the organization and the one on their membership
 * of this workspace, which are the person limits a request here must pass.
 * Where both cap them it is the one closer to its cap. A workspace's,
 * the organization's or a key's limit is everyone's, so it is not theirs here.
 */
export type MemberLimit =
  | {
      kind: "set"
      limit: AppliedLimit<OwnSpendCeiling>
      /** How many limits are on them here, this one included. */
      count: number
      /** It is the workspace's limit for each person, not one set on them alone. */
      isEveryone: boolean
    }
  | { kind: "none" }

type Default = Pick<WorkspaceBudgetDefault, "budget_id" | "provider_key_id">

/**
 * Whether any of the caller's keys can make a request now: not disabled and
 * not past its expiry, as the API keys page counts it. A member whose only key
 * has expired is where a first run starts again.
 */
export function hasActiveKey(
  keys: readonly Pick<ApiKey, "is_active" | "expires_at">[],
  now: number,
): boolean {
  return keys.some((key) => keyState(key as ApiKey, now) === "active")
}

/** The period a limit is counted over now, as it reads after "left". */
function periodNow(per: string): string {
  if (per === "") return ""
  if (per === "an hour") return "this hour"
  if (per === "a day") return "today"
  if (per === "a week") return "this week"
  if (per === "a month") return "this month"
  return "this period"
}

/**
 * The words under a limit's figure, short enough for the cell's one line:
 * what is left of it now, or that nothing may be spent.
 */
export function memberLimitLine(limit: MemberLimit): string {
  if (limit.kind === "none") return "None set on you"
  const { max, spent, per } = limit.limit
  const now = periodNow(per)
  if (max <= 0) return "Nothing may be spent"
  if (usedShare(limit.limit) >= 1) return `Used up${now ? ` ${now}` : ""}`
  return `${formatUsd(max - spent)} left${now ? ` ${now}` : ""}`
}

/**
 * The sentence under the line, said whole in the cell's two lines: who set
 * the limit, or, when it is the tightest of several, how many there are.
 */
export function memberLimitNote(
  limit: MemberLimit,
  workspace: string,
): string | undefined {
  if (limit.kind === "none") return undefined
  if (limit.count > 1) return `The tightest of ${limit.count} limits on you.`
  return limit.isEveryone
    ? `Everyone in ${workspace} has this limit.`
    : "Set on you by an owner or admin."
}

export function memberLimit({
  ceilings,
  member,
  workspaceId,
  defaults,
  now,
}: {
  ceilings: readonly OwnSpendCeiling[]
  member: Pick<OrganizationMember, "organization_member_id" | "workspaces">
  workspaceId: string
  defaults: readonly Default[]
  now: number
}): MemberLimit {
  // Only this workspace's membership: a ceiling on the caller in another
  // workspace does not reach a request billed here.
  const here = {
    organization_member_id: member.organization_member_id,
    workspaces: (member.workspaces ?? []).filter(
      (one) => one.workspace_id === workspaceId,
    ),
  }
  const limits = limitsOnPerson(resetEndedPeriods(ceilings, now), here)
  const binding = limits.binding
  if (!binding) return { kind: "none" }
  // A default on a provider key caps one provider, not the person.
  const teamDefault = defaults.find((one) => one.provider_key_id === null)
  return {
    kind: "set",
    limit: binding,
    count: limits.count,
    isEveryone:
      binding.ceiling.scope_type === "workspace_member" &&
      teamDefault?.budget_id === binding.ceiling.budget_id,
  }
}

/** Who the caller bills as, as `useCurrentOwner` resolves it. */
export interface Owner {
  userId: string | undefined
  isPending: boolean
  isFailed: boolean
}

/**
 * A read of the caller's own requests. It cannot be asked until their billing
 * id is known, so it fails with the roster; a caller with none has no
 * requests filed under them, which is an answer rather than a wait.
 */
export function ownReadState(
  owner: Owner,
  query: { data: unknown; isError: boolean },
): AttentionState {
  if (owner.isFailed) return "failed"
  if (owner.isPending) return "loading"
  if (!owner.userId) return "ready"
  return query.data !== undefined
    ? "ready"
    : query.isError
      ? "failed"
      : "loading"
}

interface MemberAttentionItem {
  id: string
  isUrgent: boolean
  text: string
  action: {
    label: string
    to: "/requests" | "/keys"
    search?: Record<string, string>
  }
}

export type MemberAttentionKey = Pick<
  ApiKey,
  | "id"
  | "key_name"
  | "key_suffix"
  | "expires_at"
  | "is_active"
  | "disabled_reason"
>

export interface MemberAttentionInput {
  now: number
  /** The caller, for the Requests filter an item opens. */
  userId: string | undefined
  states: {
    refusals: AttentionState
    failures: AttentionState
    keys: AttentionState
  }
  /** The caller's requests the gateway refused with a 403 in the last 24 hours. */
  refused: number
  /** The caller's requests in the last 24 hours, by error class. */
  day: AttentionInput["day"]
  /** The caller's own keys in the team. */
  keys: readonly MemberAttentionKey[]
}

export interface MemberAttention {
  isLoading: boolean
  items: MemberAttentionItem[]
  /** One line per source that could not be read. */
  notChecked: string[]
  /** What to say when nothing qualifies and every source answered. */
  quiet: string | undefined
}

const SOURCE_NAMES = {
  refusals: "Refusals",
  failures: "Failures",
  keys: "Your keys",
} as const

const DATE = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
})

const keyName = (key: MemberAttentionKey) =>
  key.key_name || `ending ${key.key_suffix ?? ""}`.trim()

/** Whole local days from `now` to `at`: 0 today, 1 tomorrow. */
function calendarDaysUntil(at: number, now: number): number {
  const day = (time: number) => {
    const date = new Date(time)
    return new Date(
      date.getFullYear(),
      date.getMonth(),
      date.getDate(),
    ).getTime()
  }
  return Math.round((day(at) - day(now)) / DAY_MS)
}

function keyItems(
  keys: readonly MemberAttentionKey[],
  now: number,
): MemberAttentionItem[] {
  const items: MemberAttentionItem[] = []
  for (const key of keys) {
    const name = keyName(key)
    if (key.disabled_reason) {
      items.push({
        id: `key-off:${key.id}`,
        isUrgent: true,
        text:
          key.disabled_reason === "revoked"
            ? `Your key ${name} was revoked.`
            : `Your key ${name} was disabled by an operator.`,
        action: {
          label: "Open in API keys",
          to: "/keys",
          search: { state: "disabled" },
        },
      })
      continue
    }
    if (!key.expires_at) continue
    const at = Date.parse(key.expires_at)
    if (at <= now) {
      if (now - at > EXPIRY_DAYS * DAY_MS) continue
      items.push({
        id: `key-expired:${key.id}`,
        isUrgent: true,
        text: `Your key ${name} expired on ${DATE.format(at)}.`,
        action: {
          label: "Open in API keys",
          to: "/keys",
          search: { state: "expired" },
        },
      })
      continue
    }
    if (!key.is_active || at - now > EXPIRY_DAYS * DAY_MS) continue
    const days = calendarDaysUntil(at, now)
    items.push({
      id: `key-expiring:${key.id}`,
      isUrgent: false,
      text: `Your key ${name} expires ${
        days <= 0 ? "today" : days === 1 ? "tomorrow" : `in ${days} days`
      }.`,
      action: { label: "Open in API keys", to: "/keys" },
    })
  }
  return items
}

/**
 * The band on a member's Home: their requests refused or failing in the last
 * 24 hours, and their own keys about to stop. Each item carries one action.
 * Nothing about limits: the limit's own cell says how much of it is left.
 */
export function memberAttention(input: MemberAttentionInput): MemberAttention {
  const { states, now } = input
  const { isLoading, notChecked } = readsOf(states, SOURCE_NAMES)
  const mine: Record<string, string> = input.userId
    ? { user_id: input.userId }
    : {}
  const items: MemberAttentionItem[] = []

  if (states.refusals === "ready" && input.refused > 0) {
    items.push({
      id: "refused",
      isUrgent: true,
      text: `${formatNumber(input.refused)} of your requests ${input.refused === 1 ? "was" : "were"} refused in the last 24 hours.`,
      action: {
        label: "See the refusals",
        to: "/requests",
        search: { status_code: "403", range: "24h", ...mine },
      },
    })
  }
  const failures =
    states.failures === "ready" ? countedFailures(input.day) : undefined
  if (failures) {
    items.push({
      id: "failures",
      isUrgent: failures.isUrgent,
      text: `${formatPct(failures.rate)} of your requests failed in the last 24 hours.`,
      action: {
        label: "See the failures",
        to: "/requests",
        search: { status: "error", range: "24h", ...mine },
      },
    })
  }
  if (states.keys === "ready") items.push(...keyItems(input.keys, now))

  // Most urgent first; the order above holds within each.
  items.sort((a, b) => Number(b.isUrgent) - Number(a.isUrgent))
  return {
    isLoading,
    items,
    notChecked,
    quiet:
      !isLoading && items.length === 0 && notChecked.length === 0
        ? "Nothing needs you right now. None of your requests was refused in the last 24 hours, and none of your keys expires this week."
        : undefined,
  }
}
