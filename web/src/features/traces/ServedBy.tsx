import { formatMoney, formatNumber } from "@/shared/helpers/format"

import { plural } from "./format"
import type { ServedByRow, ServedBy as ServedBySummary } from "./routing"

// The moves in words, for a reader who has not met "pinned" or "routed".
function movesPhrase({ counts }: ServedBySummary): string {
  const parts = [
    counts.fallback
      ? `${formatNumber(counts.fallback)} fell back after a failure`
      : null,
    counts.pinned
      ? `${formatNumber(counts.pinned)} stayed where the last answer came from, for its cache`
      : null,
    counts.routed
      ? `${formatNumber(counts.routed)} ${count(counts.routed, "was", "were")} routed elsewhere`
      : null,
  ].filter((part) => part !== null)
  return parts.length > 1
    ? `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}`
    : (parts[0] ?? "")
}

function count(value: number, one: string, many: string): string {
  return value === 1 ? one : many
}

// What the tree holds, counted the way it groups it: requests, the attempts they
// took, who answered and what was refused or failed.
function tallySentences(served: ServedBySummary, moves: number): string[] {
  const { tally } = served
  const attempts =
    tally.attempts > tally.requests
      ? `, ${formatNumber(tally.attempts)} attempts`
      : ""
  const unknown =
    tally.requests -
    tally.served -
    tally.failed -
    tally.refused -
    tally.cancelled
  const charge =
    tally.unservedCharged || unknown || tally.cancelled ? "" : " at no charge"
  const unserved = [
    tally.cancelled ? `${formatNumber(tally.cancelled)} disconnected` : null,
    unknown ? `${formatNumber(unknown)} without a recorded result` : null,
    tally.failed ? `${formatNumber(tally.failed)} failed` : null,
    tally.refused ? `${formatNumber(tally.refused)} refused` : null,
  ].filter((part) => part !== null)
  const sentences = [
    !unknown && !tally.cancelled && tally.served === 0 && unserved.length === 1
      ? `${plural(tally.requests, "request")}${attempts}, ${count(
          tally.requests,
          tally.refused ? "refused" : "failed",
          tally.refused ? "all refused" : "all failed",
        )}${charge}.`
      : unserved.length
        ? `${plural(tally.requests, "request")}${attempts}: ${[
            tally.served ? `${formatNumber(tally.served)} served` : null,
            ...unserved,
          ]
            .filter((part) => part !== null)
            .join(", ")}${charge}.`
        : `${plural(tally.requests, "request")}${attempts}.`,
  ]
  const [top, ...others] = tally.answeredBy
  if (top && others.length === 0) {
    const all = tally.served === tally.requests
    sentences.push(
      `${top.provider} answered ${
        all
          ? tally.served === 1
            ? "it"
            : tally.served === 2
              ? "both"
              : `all ${formatNumber(tally.served)}`
          : count(
              tally.served,
              "the one served",
              `the ${formatNumber(tally.served)} served`,
            )
      }.`,
    )
  } else if (top) {
    sentences.push(
      `${top.provider} answered ${formatNumber(top.requests)}, ${others
        .map((other) => `${other.provider} ${formatNumber(other.requests)}`)
        .join(", ")}.`,
    )
  }
  if (served.recoveredUnitCost != null && others.length === 0) {
    sentences.push(
      `Each fallback cost ${formatMoney(served.recoveredUnitCost)}, ${formatMoney(served.recoveredUnitCost * tally.recovered)} total.`,
    )
  } else if (tally.recovered) {
    sentences.push(
      `${
        tally.recovered === tally.served
          ? count(tally.served, "It was", "Each was")
          : `${formatNumber(tally.recovered)} ${count(tally.recovered, "was", "were")}`
      } answered after an earlier attempt failed.`,
    )
  } else if (tally.attempts === tally.requests && moves === 0 && tally.served) {
    sentences.push("No fallbacks.")
  }
  return sentences
}

function CostCell({ row }: { row: ServedByRow }) {
  if (row.unpriced === row.requests) return <>no price</>
  return (
    <>
      {formatMoney(row.cost)}
      {row.unpriced ? ` + ${formatNumber(row.unpriced)} no price` : null}
    </>
  )
}

const MONO = "text-mono-caption text-right whitespace-nowrap"

// Who answered the session's requests, against the offering each plan put
// first: "whether" in one sentence, and "where" and "how much" in the table.
export function ServedBy({ served }: { served: ServedBySummary }) {
  const moves =
    served.counts.fallback + served.counts.pinned + served.counts.routed
  const lead = (
    <p className="text-body text-pretty">
      {tallySentences(served, moves).join(" ")}
    </p>
  )
  if (
    (served.firstChoice === null && moves === 0) ||
    served.rows.length === 0
  ) {
    return (
      <div className="otari-gutter flex flex-col gap-3 pt-5 pb-6">{lead}</div>
    )
  }
  return (
    <div className="otari-gutter flex flex-col gap-3 pt-5 pb-6">
      {lead}
      <div className="otari-collection otari-bleed">
        <table className="w-full border-collapse max-sm:[&_tr]:px-(--gutter) sm:[&_tr>*:first-child]:pl-(--gutter) sm:[&_tr>*:last-child]:pr-(--gutter)">
          <caption className="sr-only">Served by</caption>
          <thead className="max-sm:sr-only">
            <tr className="border-b border-border-subtle text-overline">
              <th scope="col" className="py-1.5 text-left font-normal">
                Served by
              </th>
              <th scope="col" className="py-1.5 text-right font-normal">
                Requests
              </th>
              <th scope="col" className="py-1.5 pl-4 text-right font-normal">
                Cost
              </th>
              <th scope="col" className="py-1.5 pl-4 text-right font-normal">
                At 1st choice
              </th>
            </tr>
          </thead>
          <tbody>
            {served.rows.map((row) => (
              <tr
                key={row.provider}
                className="border-b border-border-subtle last:border-b-0 max-sm:grid max-sm:grid-cols-[1fr_auto] max-sm:gap-x-3 max-sm:py-2"
              >
                <th
                  scope="row"
                  className="py-2 text-left font-normal max-sm:py-0"
                >
                  <span className="text-body">{row.provider}</span>
                  {row.isFirstChoice ? (
                    <span className="text-body text-subtle">
                      {" "}
                      · first choice
                    </span>
                  ) : null}
                </th>
                <td className={`${MONO} py-2 max-sm:hidden`}>
                  {formatNumber(row.requests)}
                </td>
                <td className={`${MONO} py-2 pl-4 max-sm:py-0`}>
                  <CostCell row={row} />
                </td>
                <td
                  className={`${MONO} py-2 pl-4 text-subtle max-sm:col-span-2 max-sm:py-0 max-sm:pl-0 max-sm:text-left`}
                >
                  <span className="sm:hidden">
                    {plural(row.requests, "request")}
                    {row.atFirstChoice !== null
                      ? ` · ${formatMoney(row.atFirstChoice)} at first choice`
                      : ""}
                  </span>
                  <span className="max-sm:hidden">
                    {row.atFirstChoice !== null
                      ? formatMoney(row.atFirstChoice)
                      : "–"}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {moves > 0 ? <Sentence served={served} /> : null}
    </div>
  )
}

function Sentence({ served }: { served: ServedBySummary }) {
  const firstChoice = served.firstChoice ?? "the first choice"
  if (served.hasExtra && served.extra > 0) {
    const total = served.rows.reduce((sum, row) => sum + row.cost, 0)
    return (
      <p className="text-body text-pretty">
        <span className="text-warning">{formatMoney(served.extra)}</span> of the{" "}
        {formatMoney(total)} is above{" "}
        {served.firstChoice
          ? `${firstChoice}'s rates`
          : "the respective first-choice rates"}{" "}
        for the same tokens: {movesPhrase(served)}.
      </p>
    )
  }
  if (served.unpriced > 0) {
    return (
      <p className="text-body text-pretty">
        {plural(served.unpriced, "request")} had no price on file, so the
        session cost leaves {served.unpriced === 1 ? "it" : "them"} out and the
        difference from {firstChoice} can't be shown.
      </p>
    )
  }
  if (!served.crossModel) {
    return (
      <p className="text-body text-pretty">
        {movesPhrase(served)}. Otari has no estimate of what {firstChoice} would
        have cost.
      </p>
    )
  }
  return (
    <p className="text-body text-pretty">
      {movesPhrase(served)}. Models use different numbers of tokens, so Otari
      can’t compare costs.
    </p>
  )
}
