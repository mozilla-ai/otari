import type { TraceListItem, TraceSessionErrors } from "@/client"
import { useIsMobile } from "@/design-system/hooks/useIsMobile"
import type { ChipTone } from "@/design-system/indicators/Chip"
import { Chip } from "@/design-system/indicators/Chip"

import { classifyFailure, type FailureKind, plural, statusOf } from "./failure"

const KIND_WORD: Record<string, string> = {
  tool: "Tool failed",
  guardrail: "Guardrail",
  mcp_connect: "MCP unreachable",
}

// The row has room for three chips beside the cost; the rest are counted.
const SHOWN = 3

// Ties go to what the reader can act on: a key or an account before a class
// that only says something failed.
const RANK: Partial<Record<FailureKind, number>> = {
  out_of_funds: 0,
  plan_used_up: 0,
  plan_unpaid: 0,
  payment_required: 0,
  pricing_required: 0,
  forbidden: 1,
  credential: 1,
  provider_account: 1,
  budget: 1,
  context_too_long: 2,
  rejected: 3,
  otari_rate_limited: 3,
  rate_limited: 4,
  provider_error: 5,
  not_sent: 5,
  unknown: 6,
}

interface ErrorWord {
  key: string
  label: string
  tone: ChipTone
  count: number
  recovered: boolean
  rank: number
}

function errorWord(group: TraceSessionErrors): ErrorWord {
  const key = `${group.kind}-${group.error_class}-${group.error_code}-${group.error_reason}-${group.recovered}`
  const recovered = group.recovered ?? false
  if (group.kind !== "llm" && group.kind !== "step") {
    return {
      key,
      label: KIND_WORD[group.kind] ?? "Failed",
      tone: "danger",
      count: group.count,
      recovered,
      rank: 7,
    }
  }
  const failure = classifyFailure(
    {
      statusCode: statusOf(group.error_class),
      errorCode: group.error_code,
      errorReason: group.error_reason,
      // A group names no provider: one with no status reads as failed, not as never sent.
      provider: null,
      isCancelled: group.error_class === "client_disconnected",
      answer: recovered ? { provider: null, cost: null } : undefined,
    },
    true,
  )
  return {
    key,
    label: failure.kind === "not_sent" ? "Failed" : failure.short,
    tone: failure.tone,
    count: group.count,
    recovered,
    rank: RANK[failure.kind] ?? 6,
  }
}

// Groups the server keeps apart (a 502 and a 503) can read the same, so they
// are counted as one.
function ranked(groups: readonly TraceSessionErrors[]): ErrorWord[] {
  const merged = new Map<string, ErrorWord>()
  for (const word of groups.map(errorWord)) {
    const key = `${word.label}-${word.tone}-${word.recovered}`
    const seen = merged.get(key)
    merged.set(
      key,
      seen
        ? {
            ...seen,
            count: seen.count + word.count,
            rank: Math.min(seen.rank, word.rank),
          }
        : { ...word, key },
    )
  }
  return [...merged.values()].sort(
    (a, b) =>
      Number(a.recovered) - Number(b.recovered) ||
      a.rank - b.rank ||
      b.count - a.count,
  )
}

function counted(word: ErrorWord): string {
  return word.count > 1 ? `${word.label} × ${word.count}` : word.label
}

function said(word: ErrorWord): string {
  return word.recovered ? `${counted(word)}, recovered` : counted(word)
}

function sentence(words: readonly ErrorWord[]): string {
  const failed = words.filter((word) => !word.recovered).map(counted)
  const recovered = words.filter((word) => word.recovered).map(counted)
  if (recovered.length === 0) return failed.join(", ")
  return failed.length === 0
    ? `Recovered: ${recovered.join(", ")}`
    : `${failed.join(", ")}; recovered: ${recovered.join(", ")}`
}

// A session's failures by kind, each counted once per request: those that
// failed the session in red, those another provider recovered in amber. A
// phone's card writes them out, since chips would run off its edge. A session
// listed before the kinds were recorded says only how many there were.
export function SessionErrors({ session }: { session: TraceListItem }) {
  const isMobile = useIsMobile()
  const words = ranked(session.errors ?? [])
  if (words.length === 0) {
    return session.error_count ? (
      <Chip tone="danger" className="whitespace-nowrap">
        {plural(session.error_count, "error")}
      </Chip>
    ) : (
      <span className="text-subtle">—</span>
    )
  }
  if (isMobile) {
    return <span className="text-body">{sentence(words)}</span>
  }
  const shown = words.slice(0, SHOWN)
  const rest = words.slice(SHOWN)
  return (
    <span className="flex min-w-0 items-center gap-1.5">
      {shown.map((word) => (
        <Chip
          key={word.key}
          tone={word.tone}
          className="shrink-0 whitespace-nowrap"
        >
          {word.label}
          {word.count > 1 ? (
            <span className="ml-1 tabular-nums">× {word.count}</span>
          ) : null}
          {word.recovered ? <span className="sr-only">, recovered</span> : null}
        </Chip>
      ))}
      {rest.length > 0 ? (
        <span
          className="shrink-0 text-caption whitespace-nowrap"
          title={rest.map(said).join(", ")}
        >
          +{rest.length} more
          <span className="sr-only">: {rest.map(said).join(", ")}</span>
        </span>
      ) : null}
    </span>
  )
}
