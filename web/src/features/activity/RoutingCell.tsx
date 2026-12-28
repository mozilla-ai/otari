import type { UsageEntry } from "@/client"
import { describeAttempt, type GroupOutcome } from "./activityModel"
import { describeMoveSentence, describeRecoveredSentence } from "./routingMove"

// The Routing column: the policy the caller named, then where this row sits in its
// plan and how that turned out.
export function RoutingCell({
  entry,
  outcome,
}: {
  entry: UsageEntry
  outcome: GroupOutcome | null
}) {
  // Blank, not an em-dash, when the request named a plain model. This column is
  // sparse by nature (most rows are unrouted), and a placeholder on every one of
  // them would add noise to every scan while saying nothing.
  if (entry.policy_name == null) return null
  const move =
    describeMoveSentence(entry, outcome) ??
    describeRecoveredSentence(entry, outcome)
  const sentence = move
    ? `${move.lead}${move.rest}`
    : describeAttempt(entry, outcome)
  // One line in the table, from md up: the policy keeps its width first and the
  // outcome takes what is left, since Status already says how the attempt went.
  // A row that left its first choice leads with that instead, since "Absorbed"
  // alone reads as a failure. The title holds the whole of it. A phone's card
  // has no row pitch to keep, so it stacks and wraps.
  return (
    <span
      className={`flex leading-tight md:items-baseline md:gap-2 ${
        move
          ? "flex-col-reverse md:flex-row-reverse md:justify-end"
          : "flex-col md:flex-row"
      }`}
      title={sentence ? `${entry.policy_name}: ${sentence}` : entry.policy_name}
    >
      <span
        className={`text-foreground md:truncate ${
          move ? "md:min-w-0" : "md:max-w-full md:shrink-0"
        }`}
      >
        {entry.policy_name}
      </span>
      {/* Non-color signal: the outcome is spelled out, so the amber row tint is
          never the only thing carrying the meaning. */}
      {move ? (
        <span className="text-caption break-words md:max-w-full md:shrink-0 md:truncate">
          <span
            className={move.tone === "warning" ? "text-warning" : "text-info"}
          >
            {move.lead}
          </span>
          {move.rest}
        </span>
      ) : sentence ? (
        <span className="text-caption break-words md:min-w-0 md:truncate">
          {sentence}
        </span>
      ) : null}
    </span>
  )
}
