/**
 * The formatters deliberately differ from `shared/helpers/format.ts` on
 * rounding, grouping and the absent-value spelling.
 */

import type { ChargeLine, UsageEntry } from "@/client"
import { isUnitChargeLine } from "@/client"
import { formatDuration } from "@/features/traces/format"
import { API_ROOT } from "@/shared/api/client"
import {
  formatMoney,
  formatNumber,
  formatTokensCompact,
  formatUsdCompact,
} from "@/shared/helpers/format"
import {
  ACTIVITY_DEFAULT_KEY,
  ACTIVITY_PRESETS,
  CUSTOM_KEY,
  findPreset,
  isoAgo,
  YEAR_SPAN_S,
} from "@/shared/helpers/timeRange"

// ---------- formatting ----------

export function formatUSD(value: number | null): string {
  return value === null ? "—" : formatMoney(value)
}

// The log's number lanes are sized to "999,999" and "$9,999.99". Past those a
// value goes compact ("1.23B", "$12.3M") rather than spilling into the next
// lane; the caller puts the exact figure in the title.
export const isCompactCount = (value: number) => Math.abs(value) >= 1_000_000
export const isCompactUSD = (value: number) => Math.abs(value) >= 10_000

export function formatTokenLane(value: number | null): string {
  if (value === null) return "—"
  return isCompactCount(value)
    ? formatTokensCompact(value)
    : formatNumber(value)
}

export function formatUSDLane(value: number | null): string {
  if (value === null || !isCompactUSD(value)) return formatUSD(value)
  return formatUsdCompact(value)
}

// The full grouped count rather than the compact `formatTokens`: a request log
// is read for the exact number of tokens a call billed, where a tile is read
// for scale.
export function formatTokenCount(value: number | null): string {
  return value === null ? "—" : formatNumber(value)
}

// A charge line is discriminated by which rate it carries: token meters price per
// million, gateway-run tool meters price per call.

// Token lines first, tool lines after, each group keeping the order the writers
// emitted. "Billed meters" otherwise reads as an unordered mix once a row has both.
export function sortChargeLines(lines: readonly ChargeLine[]): ChargeLine[] {
  return [...lines].sort(
    (a, b) => Number(isUnitChargeLine(a)) - Number(isUnitChargeLine(b)),
  )
}

// A row that recorded no latency (historical rows, batch jobs) renders as an em
// dash so the column stays aligned, which is what the shared helper's
// `undefined` leaves each surface to decide.
export function formatLatencyCell(ms: number | null): string {
  // Rolled up past a minute ("3h 03m", not "11000.00 s"), and never negative: a
  // clock step between the start and end stamps is not a time anyone waited.
  return ms === null ? "—" : formatDuration(Math.max(0, ms))
}

// Coarser than the settled Total time column: this is a wall-clock wait an
// operator is watching rather than a measurement, so sub-second precision is
// noise. Minutes appear because a stuck local model is the case this exists for.
export function formatElapsed(ms: number): string {
  const seconds = Math.floor(ms / 1000)
  if (seconds < 60) return `${seconds}s`
  const minutes = Math.floor(seconds / 60)
  return `${minutes}m ${String(seconds % 60).padStart(2, "0")}s`
}

// Stable row-key getter and row class so DataTable's per-row cache holds
// across re-renders (see the DataTable docstring); an inline arrow here would
// rebuild every row on each selection click.
export const getActivityRowKey = (entry: UsageEntry): string => entry.id

// An absorbed attempt is a failure a routing policy recovered from, so the
// request it belongs to succeeded. Styling it like an error would make a working
// fallback chain read as an outage, which is the same reason the server keeps it
// out of error_count. Amber says "something happened here" without saying "this
// request failed".
export const getActivityRowClassName = (
  entry: UsageEntry,
): string | undefined => {
  if (entry.status === "error")
    return "bg-danger-subtle [--row-ground:var(--color-danger-subtle)]"
  if (entry.status === "absorbed")
    return "bg-warning-subtle [--row-ground:var(--color-warning-subtle)]"
  return undefined
}

// ---------- filter option sets ----------
//
// The time presets and window math live in `@/shared/helpers/timeRange` (see the
// ActivityTimeline selector). Activity keeps a
// truthful "All": its raw list endpoint applies no default and no clamp, so an
// omitted start really is all-time.

export const STATUS_OPTIONS: { label: string; value: string }[] = [
  { label: "All", value: "" },
  { label: "Success", value: "success" },
  { label: "Error", value: "error" },
  // An attempt a routing policy recovered from. Listed because the rows are
  // rendered and styled distinctly, so an operator who spots one has to be able
  // to filter to the rest of them.
  { label: "Absorbed", value: "absorbed" },
  // A stream the client abandoned, billed from an estimate.
  { label: "Incomplete", value: "incomplete" },
]

export const PRICED_OPTIONS: { label: string; value: string }[] = [
  { label: "All", value: "" },
  { label: "Priced", value: "true" },
  { label: "Unpriced", value: "false" },
]

export const PAID_BY_OPTIONS: { label: string; value: string }[] = [
  { label: "All", value: "" },
  { label: "Hosted", value: "true" },
  { label: "Own keys", value: "false" },
]

// Gateway-run tools an operator can filter on. "Any tool" also matches MCP tools,
// whose names come from the caller's own server and so cannot be enumerated here.
export const TOOL_OPTIONS: { label: string; value: string }[] = [
  { label: "All", value: "" },
  { label: "Any tool", value: "any" },
  { label: "Web search", value: "web_search" },
  { label: "Web fetch", value: "web_fetch" },
  { label: "Code execution", value: "code_execution" },
]

// Resolve the query window. Explicit start_date/end_date bounds (a custom range,
// or a link that carries one) take precedence; otherwise a preset anchors
// `start` to "now minus N", and "all" (or an empty custom range) leaves it open.
// `now` is a parameter, not a call inside, so a caller deriving more than one
// window can hand both the same clock reading. Read independently they land
// milliseconds apart, and `winOutsideExtent` in `ActivityPage` compares two of
// them for strict inequality, so drift of a single millisecond changes what the
// page does.
export function resolveWindow(
  range: string,
  start: string,
  end: string,
  now: number = Date.now(),
): { start?: string; end?: string } {
  if (start || end) {
    return { start: start || undefined, end: end || undefined }
  }
  if (range === CUSTOM_KEY) {
    return {}
  }
  const preset =
    findPreset(ACTIVITY_PRESETS, range) ??
    findPreset(ACTIVITY_PRESETS, ACTIVITY_DEFAULT_KEY)
  const seconds = preset?.seconds ?? null
  return {
    start: seconds == null ? undefined : isoAgo(seconds, now),
    end: undefined,
  }
}

// The histogram extent (what the bars span), which is *not* always the list
// window. For bounded presets it matches `resolveWindow`. Any range with no
// rolling start of its own (the unbounded "All", or the `custom` sentinel) gets an
// explicit year-long start instead: the list genuinely omits its start there, but
// the summary endpoint would then apply a hidden 30-day default, so the bars would
// silently show a rolling month while the caption reads "All time". The explicit
// start gives a deterministic, draggable span (the axis shows exactly what it
// covers) while the list stays all-time.
export function resolveExtentWindow(
  range: string,
  now: number = Date.now(),
): { start?: string; end?: string } {
  const win = resolveWindow(range, "", "", now)
  if (win.start) return win
  const preset = findPreset(ACTIVITY_PRESETS, range)
  if (preset?.seconds == null) return { start: isoAgo(YEAR_SPAN_S, now) }
  return win
}

// The column's words, in their own casing, rather than `status.toUpperCase()`
// on the raw enum: a repeated column carries its labels in the case they are
// written in, and uppercase emphasis would fall equally on the
// successes, which is the last thing a column built to surface exceptions
// wants to draw the eye to. Unknown values still render their slug.
const STATUS_LABELS: Record<string, string> = {
  error: "Error",
  absorbed: "Absorbed",
  incomplete: "Incomplete",
  skipped: "Skipped",
  success: "Success",
}

// How the gateway marks an absorbed row whose candidate was skipped rather than
// called (`SKIPPED_ATTEMPT_PREFIX` in `api/routes/_pipeline.py`): a model a
// per-model rate limit had no room on, so the request moved to the next one.
const SKIPPED_ATTEMPT_PREFIX = "Skipped: "

/** Whether this row is a candidate the routing walk skipped without calling it. */
export function isSkippedAttempt(entry: UsageEntry): boolean {
  return (
    entry.status === "absorbed" &&
    (entry.error_message ?? "").startsWith(SKIPPED_ATTEMPT_PREFIX)
  )
}

/** Why a skipped candidate was skipped, as the gateway worded it. */
export function describeSkip(entry: UsageEntry): string {
  return (entry.error_message ?? "").slice(SKIPPED_ATTEMPT_PREFIX.length)
}

/** The status word a row shows: a skip is not a failure, so it does not say "Absorbed". */
export function displayStatus(entry: UsageEntry): string {
  return isSkippedAttempt(entry) ? "skipped" : entry.status
}

// Why a candidate was skipped, short enough for a row: "rate limit 'x' full" when
// a per-model limit had no room, "too large for rate limit 'x'" when the request's
// token estimate alone is over it (`_count_rule` in `rate_limit.py`).
function skipCause(entry: UsageEntry): string {
  const reason = describeSkip(entry)
  const rule = /rate limit '([^']+)'/i.exec(reason)?.[1]
  if (!rule) return "could not serve"
  return reason.startsWith("Request needs")
    ? `too large for rate limit '${rule}'`
    : `rate limit '${rule}' full`
}

function skipReason(entry: UsageEntry): string {
  return `skipped, ${skipCause(entry)}`
}

export function describeStatus(status: string): string {
  return STATUS_LABELS[status] ?? status
}

// Friendly labels for known provenance sources; unknown sources render their slug.
const SOURCE_LABELS: Record<string, string> = {
  gateway: "Gateway",
  claude_code: "Claude Code",
  codex: "Codex",
}

export function describeSource(source: string): string {
  return SOURCE_LABELS[source] ?? source
}

/**
 * The path a request was called on. A row this gateway served stores its
 * endpoint as an identifier without the API's mount (`/v1/chat/completions`,
 * which is also a pricing key), so the mount is put back for display; an
 * imported row's endpoint is whatever its source reported.
 */
export function calledPath(
  entry: Pick<UsageEntry, "endpoint" | "source">,
): string {
  return entry.source === "gateway" && entry.endpoint.startsWith("/v1/")
    ? `${API_ROOT}${entry.endpoint.slice("/v1".length)}`
    : entry.endpoint
}

// ---------- token composition ----------
//
// One total is the least useful number on the row: on a cached agent workload it
// is ~98% cache read, so every row shows a large, similar-looking figure. The
// row shows input and output apart, and Input names its cache share.

export interface TokenComposition {
  // Input tokens billed at the full input rate (the prompt minus whatever was
  // served from, or written to, the cache).
  fresh: number
  cacheRead: number
  cacheWrite: number
  output: number
  total: number
}

export function readPositive(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? value
    : 0
}

// Split a row's tokens into fresh input / cache read / cache write / output, or
// null when the row carries no usage at all (an error before the provider replied).
//
// `billing_meters` is preferred because it is the *normalized* view: providers
// disagree on whether cache reads and writes are counted inside `prompt_tokens`
// (OpenAI: yes, Anthropic: no), and the row does not record which convention its
// numbers follow, so the raw columns alone cannot be split reliably. The writers
// resolve that when they price a row, so meters are present for any priced row.
// Failing that, assume the subset convention and clamp, which is exact whenever
// there is no cache usage to misattribute.
export function buildTokenComposition(
  entry: UsageEntry,
): TokenComposition | null {
  // Per key, not per object: a row can carry meters for its gateway-run tool calls
  // while its tokens were never metered (an unpriced model still owes for the
  // searches it ran). Keying off the object's presence would then read every token
  // as 0 and the bar would vanish from a row that has real tokens.
  const meters = entry.billing_meters ?? null
  const meter = (key: string, fallback: number | null): number =>
    meters && typeof meters[key] === "number"
      ? readPositive(meters[key])
      : readPositive(fallback)
  const totalInput = meter("total_input_tokens", entry.prompt_tokens)
  const cacheRead = meter("cache_read_tokens", entry.cache_read_tokens)
  const cacheWrite = meter("cache_write_tokens", entry.cache_write_tokens)
  const output = meter("completion_tokens", entry.completion_tokens)
  const fresh = Math.max(0, totalInput - cacheRead - cacheWrite)
  const total = fresh + cacheRead + cacheWrite + output
  return total > 0 ? { fresh, cacheRead, cacheWrite, output, total } : null
}

// A row's gateway-run tool calls, read out of the reserved `tools` meter namespace.
// Nested under one key so a caller-named MCP tool can never collide with a token
// meter (which the billed-token SQL and `buildTokenComposition` both read by name).
export type ToolUsage = {
  tool: string
  billed: number
  errors: number
  unitRate: number | null
}

export function listToolUsage(entry: UsageEntry): ToolUsage[] {
  const nested = entry.billing_meters?.tools
  if (!nested || typeof nested !== "object") return []
  return Object.entries(nested as Record<string, unknown>)
    .flatMap(([tool, counts]) => {
      if (!counts || typeof counts !== "object") return []
      const record = counts as Record<string, unknown>
      const billed = readPositive(record.billed)
      const errors = readPositive(record.errors)
      if (!billed && !errors) return []
      const rate = record.unit_rate
      return [
        {
          tool,
          billed,
          errors,
          unitRate: typeof rate === "number" ? rate : null,
        },
      ]
    })
    .sort((a, b) => b.billed - a.billed || a.tool.localeCompare(b.tool))
}

// "web search x3" / "web search x3, 1 failed". The tool name is de-underscored for
// reading; failures are named rather than folded into the count, because a failed
// call is not billed and an operator chasing a cost needs that distinction.
export function formatToolUsage(usage: ToolUsage): string {
  const label = usage.tool.replaceAll("_", " ")
  const parts = usage.billed ? [`${label} \u00d7${usage.billed}`] : [label]
  if (usage.errors) parts.push(`${usage.errors} failed`)
  return parts.join(", ")
}

// Cost attributable to gateway-run tools on this row, from the rate stored with the
// row rather than the live price, so a historical row reads as it was billed.
export function computeToolCost(entry: UsageEntry): number | null {
  const usages = listToolUsage(entry).filter((usage) => usage.billed > 0)
  if (usages.some((usage) => usage.unitRate === null)) return null
  return usages.reduce(
    (sum, usage) => sum + usage.billed * (usage.unitRate ?? 0),
    0,
  )
}

// The pricing key a usage row bills against. A row stores the instance and the
// bare model separately (`log_usage` is called with `provider=resolved.instance,
// model=resolved.model`, and a gateway rejection logs the same pair), while
// pricing is looked up as `instance:model` (`find_model_pricing`), so the key has
// to be rebuilt from both: `entry.model` alone is prefix-less and would store a
// price nothing ever reads. A row whose selector never resolved carries no
// provider and its model is the raw selector, so that is used as-is.
export function findPricingSelector(entry: UsageEntry): string {
  if (!entry.provider) return entry.model
  return entry.model.startsWith(`${entry.provider}:`)
    ? entry.model
    : `${entry.provider}:${entry.model}`
}

// ---------- routing ----------
//
// A routed request writes one usage row per attempt (all sharing a
// `request_group_id`), so a single row answers only half of what an operator
// wants: "attempt 1 of 2 failed" without saying what served the request. These
// helpers turn the stored attribution into the sentence the Routing column shows,
// and reassemble a plan from the rows of one group.

// Plain English for a compiled attempt's `selection_reason`. The stored values are
// the compiler's vocabulary (`static`, `default`, `on_failure`, `condition:<keys>`,
// `router:<name>`): precise, and meaningless to a reader who has not read the
// compiler. An unrecognized value is de-underscored rather than dropped, since the
// set is open by construction (a condition or router name comes from config).
export function describeSelectionReason(
  reason: string | null | undefined,
): string | null {
  if (!reason) return null
  if (reason === "static") return "the policy's only target"
  if (reason === "default") return "the policy's default target"
  if (reason === "on_failure") return "a fallback candidate"
  if (reason === "catalog") return "the catalog's first choice"
  if (reason.startsWith("condition:")) {
    const keys = reason
      .slice("condition:".length)
      .split(",")
      .filter(Boolean)
      .join(", ")
    return keys ? `matched on ${keys}` : "matched a condition"
  }
  if (reason.startsWith("router:")) {
    const name = reason.slice("router:".length)
    return name ? `chosen by router ${name}` : "chosen by a router"
  }
  return reason.replaceAll("_", " ")
}

// What a group's request ended up doing, read off its outcome row. Absorbed rows
// are attempts the policy recovered from, so exactly one row per finished group is
// the outcome: the attempt that served, or the terminal failure.
export interface GroupOutcome {
  /** Qualified target of the attempt that served, or null when none did. */
  servedBy: string | null
  servedPosition: number | null
  /** The candidates skipped before it, each as "target (why)", when the page holds their rows. */
  spilledFrom: string[]
  /** The attempts that failed before it, when the page holds their rows. Absent when none did. */
  failures?: { selector: string; statusCode: number | null }[]
  /** The stream was cut off. Absent otherwise. */
  isInterrupted?: true
}

// Index the outcome of every group represented in `rows`. Built from rows the page
// already holds first, then filled in from a batched lookup, so the common case
// (a group's attempts are adjacent in a newest-first list) costs no extra request.
export function indexGroupOutcomes(
  rows: readonly UsageEntry[],
): Map<string, GroupOutcome> {
  const skipped = new Map<string, string[]>()
  const failures = new Map<string, NonNullable<GroupOutcome["failures"]>>()
  for (const row of sortPlanRows(rows)) {
    if (!row.request_group_id || row.status !== "absorbed") continue
    if (isSkippedAttempt(row)) {
      skipped.set(row.request_group_id, [
        ...(skipped.get(row.request_group_id) ?? []),
        `${findPricingSelector(row)} (${skipCause(row)})`,
      ])
    } else {
      failures.set(row.request_group_id, [
        ...(failures.get(row.request_group_id) ?? []),
        { selector: findPricingSelector(row), statusCode: row.status_code },
      ])
    }
  }
  return new Map(
    rows.flatMap((row): [string, GroupOutcome][] =>
      row.request_group_id && row.status !== "absorbed"
        ? [
            [
              row.request_group_id,
              {
                servedBy:
                  row.status === "success" ? findPricingSelector(row) : null,
                servedPosition:
                  row.status === "success"
                    ? (row.attempt_position ?? null)
                    : null,
                spilledFrom: skipped.get(row.request_group_id) ?? [],
                ...(failures.has(row.request_group_id)
                  ? { failures: failures.get(row.request_group_id) }
                  : {}),
                ...(row.status === "incomplete" ? { isInterrupted: true } : {}),
              },
            ],
          ]
        : [],
    ),
  )
}

// Groups whose served row is on this page while an earlier attempt's row is not,
// which a page boundary does. Their outcome is known but incomplete: without the
// earlier rows, the served row cannot say what it spilled over from.
export function findGroupsMissingEarlierAttempts(
  rows: readonly UsageEntry[],
): string[] {
  const positions = new Map<string, Set<number>>()
  for (const row of rows) {
    if (!row.request_group_id || row.attempt_position == null) continue
    const seen = positions.get(row.request_group_id) ?? new Set<number>()
    seen.add(row.attempt_position)
    positions.set(row.request_group_id, seen)
  }
  return rows.flatMap((row) => {
    const position = row.attempt_position ?? 1
    if (row.status !== "success" || !row.request_group_id || position <= 1)
      return []
    const seen = positions.get(row.request_group_id) ?? new Set<number>()
    for (let earlier = 1; earlier < position; earlier += 1) {
      if (!seen.has(earlier)) return [row.request_group_id]
    }
    return []
  })
}

// The row that stands for request `requestId` among `rows`: its outcome (the
// attempt that served, or the terminal failure), else its latest attempt while the
// request is still settling. `requestId` is the `Otari-Request-ID` the caller got
// back, which every row the request wrote carries as its `request_group_id`.
export function findRequestOutcome(
  rows: readonly UsageEntry[],
  requestId: string,
): UsageEntry | undefined {
  const attempts = sortPlanRows(
    rows.filter((row) => row.request_group_id === requestId),
  )
  return (
    attempts.find((row) => row.status !== "absorbed") ??
    attempts[attempts.length - 1]
  )
}

// One line of prose for a row's place in its plan, replacing the "attempt 1/2 ·
// default" shorthand: that read as a fraction of something unnamed, said nothing
// about whether the attempt worked, and pointed at no other row. `outcome` is the
// group's outcome when it is known, which is what lets an absorbed row name the
// model that served in its place.
export function describeAttempt(
  entry: UsageEntry,
  outcome: GroupOutcome | null,
): string | null {
  const reason = describeSelectionReason(entry.selection_reason)
  const position = entry.attempt_position
  const total = entry.attempt_count
  // A policy with one candidate has no plan to place the row in, so the only thing
  // worth saying is why that candidate was picked. One exception: a lone
  // `on_failure` attempt means the primary never ran, which reads very differently
  // from "a fallback served" when nothing was tried first.
  if (position == null || total == null || total <= 1) {
    if (
      entry.selection_reason === "on_failure" &&
      (entry.routing_plan?.dropped?.length ?? 0) > 0
    ) {
      return "a fallback candidate; the primary was left out before dispatch"
    }
    return reason
  }
  const attempt = `attempt ${position} of ${total}`
  if (isSkippedAttempt(entry)) {
    return outcome?.servedBy
      ? `${attempt} ${skipReason(entry)}, served by ${outcome.servedBy}`
      : `${attempt} ${skipReason(entry)}`
  }
  if (entry.status === "absorbed") {
    if (outcome?.servedBy)
      return `${attempt} failed, served by ${outcome.servedBy}`
    if (outcome?.isInterrupted)
      return `${attempt} failed, and the request was interrupted`
    // Not "and so did the rest": the group's outcome row is an error, but the walk
    // may have stopped on it (a non-retryable status, a lock-in) with later
    // candidates never called, which is what that row's own sentence says.
    if (outcome) return `${attempt} failed, and the request ended in an error`
    return `${attempt} failed, fell back`
  }
  if (entry.status === "error") {
    // The walk stops early on a non-retryable failure, a lock-in, or a
    // gateway-side refusal, so the later candidates were not necessarily tried.
    return position < total
      ? `${attempt} failed, no further candidate tried`
      : `${attempt} failed, plan exhausted`
  }
  if (entry.status === "incomplete") return `${attempt} was interrupted`
  const served = reason
    ? `served on ${attempt} (${reason})`
    : `served on ${attempt}`
  const spilledFrom = outcome?.spilledFrom ?? []
  return spilledFrom.length > 0
    ? `${served}, spilled over from ${spilledFrom.join(", ")}`
    : served
}

// Per-attempt outcome for the plan table. Terser than the row sentence, which has
// to stand alone; here the table's shape already says which attempt this is.
export function describeAttemptOutcome(entry: UsageEntry): string {
  if (isSkippedAttempt(entry)) return `skipped: ${describeSkip(entry)}`
  if (entry.status === "absorbed")
    return entry.status_code === null
      ? "failed, fell back"
      : `failed ${entry.status_code}, fell back`
  if (entry.status === "error")
    return entry.status_code === null ? "failed" : `failed ${entry.status_code}`
  if (entry.status === "incomplete") return "interrupted"
  return "served the request"
}

// Attempts in plan order. `attempt_position` is authoritative; timestamp is the
// tiebreaker for a row written before the column existed, or a group whose rows
// share a position (which would be a writer bug, not something to hide).
export function sortPlanRows(rows: readonly UsageEntry[]): UsageEntry[] {
  return [...rows].sort(
    (a, b) =>
      (a.attempt_position ?? 0) - (b.attempt_position ?? 0) ||
      a.timestamp.localeCompare(b.timestamp),
  )
}
