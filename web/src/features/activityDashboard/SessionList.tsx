import { Link } from "@tanstack/react-router"
import { Fragment, type ReactNode, useState } from "react"
import { HarnessMark } from "@/shared/components/marks/BrandMark"
import { formatCount, formatMoney } from "@/shared/helpers/format"
import { Blank } from "./Figure"
import { fillOf } from "./lanes"
import type { Ledger } from "./ledger"
import { dayAfter } from "./period"
import { type SessionDay, type SessionRow, traceOf } from "./sessions"
import { TokenBlock, tokensByModel } from "./TokenBlock"
import { clock, dayName } from "./time"
import { tokensOf } from "./tokenSize"
import { type Done, useDone } from "./useDone"
import { clocked, counted } from "./words"

/** Rows of the first day to begin with, and of each one after it. */
const FIRST = 12
const THEN = 8
const MORE = 50
const DAYS = 7

const COLUMNS =
  "@min-[60rem]:grid-cols-[5.5rem_6rem_13rem_minmax(0,3.6fr)_minmax(0,1fr)_4.5rem_4.5rem_5rem]"
/** Two lines where there is little room, and one line of columns where there is more. */
const ROW = `grid h-14 grid-cols-[4rem_minmax(0,1fr)_auto] content-center items-center gap-x-4 gap-y-0.5 border-b border-border-subtle px-(--pad) text-caption last:border-border @min-[60rem]:h-9 @min-[60rem]:gap-0 @min-[60rem]:pointer-coarse:h-11 ${COLUMNS}`
/** Where each part goes in both. Of the two lines, the second has the models and the repo in one place. */
const AT = {
  started: "col-start-1 row-start-2 @min-[60rem]:row-start-1",
  size: "col-start-1 row-start-1 @min-[60rem]:col-start-2",
  where:
    "col-start-2 row-start-2 flex min-w-0 items-center gap-2 @min-[60rem]:contents",
  models: "@min-[60rem]:col-start-3 @min-[60rem]:row-start-1",
  session: "col-start-2 row-start-1 @min-[60rem]:col-start-4",
  repo: "max-w-1/2 shrink-0 @min-[60rem]:col-start-5 @min-[60rem]:row-start-1 @min-[60rem]:max-w-none",
  failed:
    "col-start-3 row-start-2 @min-[60rem]:col-start-6 @min-[60rem]:row-start-1",
  took: "hidden @min-[60rem]:col-start-7 @min-[60rem]:block",
  cost: "col-start-3 row-start-1 @min-[60rem]:col-start-8",
}
const DAY_ROW =
  "flex h-9 items-center gap-3 border-b border-border bg-surface-alt px-(--pad) text-caption"
const NUMBER = "text-right text-mono-caption tabular-nums"

const Head = () => (
  <div
    aria-hidden
    className={`hidden h-10 items-center border-b border-border px-(--pad) text-caption text-subtle @min-[60rem]:grid ${COLUMNS}`}
  >
    <span>Started</span>
    <span>Tokens</span>
    <span>Models</span>
    <span>Session</span>
    <span>Repo</span>
    <span />
    <span className="text-right">Took</span>
    <span className="text-right">Cost</span>
  </div>
)

const NAMES = ["w-40", "w-52", "w-32", "w-44", "w-36", "w-48", "w-28", "w-56"]

/** The list with room for a screen of it. */
export const SessionListLoading = () => (
  <section className="@container">
    <Head />
    <div data-stands>
      <div className={DAY_ROW}>
        <Blank className="w-10" />
        <Blank className="w-20" />
        <Blank className="ml-auto w-12" />
      </div>
      {NAMES.map((name) => (
        <div key={name} className={ROW}>
          <span className={AT.started}>
            <Blank className="w-12" />
          </span>
          <span className={AT.size}>
            <Blank className="w-16" />
          </span>
          <span className={AT.where}>
            <span className={AT.models}>
              <Blank className="w-32" />
            </span>
            <span className={AT.repo}>
              <Blank className="w-14" />
            </span>
          </span>
          <span className={AT.session}>
            <Blank className={name} />
          </span>
          <span className={`${AT.took} text-right`}>
            <Blank className="w-7" />
          </span>
          <span className={`${AT.cost} text-right`}>
            <Blank className="w-10" />
          </span>
        </div>
      ))}
    </div>
  </section>
)

interface ListProps {
  ledger: Ledger
  days: SessionDay[]
  now: number
}

export function SessionList(props: ListProps) {
  if (props.days.length) return <Days {...props} />
  return (
    <p className="border-b border-border px-(--pad) py-10 text-caption">
      Nothing ran in this view.
    </p>
  )
}

function Days({ ledger, days, now }: ListProps) {
  const [asked, setAsked] = useState<ReadonlyMap<number, number>>(new Map())
  const [shownDays, setShownDays] = useState(DAYS)
  const shown = days.slice(0, shownDays)
  const done = useDone(
    ledger,
    shown[shown.length - 1].day,
    dayAfter(shown[0].day, 1),
  )
  return (
    <section aria-label="Sessions" className="@container">
      <Head />
      <div data-arrives>
        {shown.map(({ day, rows, tokens, cost }, i) => {
          const count = (i ? THEN : FIRST) + (asked.get(day) ?? 0)
          const left = rows.length - count
          const name = dayName(day, now)
          return (
            <Fragment key={day}>
              <div className={DAY_ROW}>
                <span className="text-foreground">{name}</span>
                <span>{counted(rows.length, "session", "sessions")}</span>
                <span>{tokensOf(tokens).join("")} tokens</span>
                <span className={`${NUMBER} ml-auto text-foreground`}>
                  {formatMoney(cost)}
                </span>
              </div>
              <ul aria-label={name}>
                {rows.slice(0, count).map((row) => (
                  <Row key={row.key} row={row} ledger={ledger} done={done} />
                ))}
              </ul>
              {left > 0 ? (
                <More
                  onPress={() =>
                    setAsked(
                      new Map(asked).set(day, (asked.get(day) ?? 0) + MORE),
                    )
                  }
                >
                  Show {formatCount(Math.min(MORE, left))} more from{" "}
                  {/^(To|Yes)/.test(name) ? name.toLowerCase() : name}
                </More>
              ) : null}
            </Fragment>
          )
        })}
        {days.length > shownDays ? (
          <More onPress={() => setShownDays(shownDays + DAYS)}>
            Show earlier days
          </More>
        ) : null}
      </div>
    </section>
  )
}

function More({
  onPress,
  children,
}: {
  onPress: () => void
  children: ReactNode
}) {
  return (
    <button
      type="button"
      onClick={onPress}
      className="block h-10 w-full border-b border-border px-(--pad) text-left text-caption hover:bg-surface-alt hover:text-foreground focus-visible:otari-focus-ring-inset pointer-coarse:h-11"
    >
      {children}
    </button>
  )
}

function Row({
  row,
  ledger,
  done,
}: {
  row: SessionRow
  ledger: Ledger
  done: Done
}) {
  const agent = ledger.agents[row.agent]
  const did = done.didOf(row)
  // Where no tool ran, a reply is all there was.
  const said = did === "" && row.failed < row.calls ? "Answered" : (did ?? "")
  const named = row.branch || row.name
  const isBlank = !named && did === undefined && done.isReading
  const title = named || said || agent?.name || "Session"
  const label = [
    // One with no branch, name or tools goes by its agent already.
    ...new Set([title, row.repo, agent?.name].filter(Boolean)),
    clock(row.start),
    `${tokensOf(row.tokens).join("")} tokens`,
    ...tokensByModel(row).map(
      ([lane, tokens]) =>
        `${ledger.models[lane]?.name ?? "Other"} ${tokensOf(tokens).join("")}`,
    ),
    formatMoney(row.cost),
    "open in Traces",
  ].join(", ")
  return (
    <li
      className={`relative hover:bg-surface-alt has-focus-visible:bg-surface-alt ${ROW}`}
    >
      <Link
        to="/traces"
        search={traceOf(row, ledger)}
        aria-label={label}
        className="absolute inset-0 focus-visible:otari-focus-ring-inset"
      />
      <span
        className={`${AT.started} text-mono-caption whitespace-nowrap text-subtle`}
      >
        {clock(row.start)}
      </span>
      <span className={`${AT.size} flex self-stretch`}>
        <TokenBlock row={row} ledger={ledger} />
      </span>
      <span className={AT.where}>
        <Models lanes={row.models} ledger={ledger} />
        <span className={`${AT.repo} truncate text-subtle @min-[60rem]:pr-3`}>
          {row.repo}
        </span>
      </span>
      <span
        className={`${AT.session} flex min-w-0 items-center gap-2 @min-[60rem]:gap-3 @min-[60rem]:pr-4`}
      >
        <span className="flex shrink-0">
          <HarnessMark harness={agent?.id ?? null} step={14} />
        </span>
        {isBlank ? (
          <Blank className="w-40" />
        ) : (
          <span className="flex min-w-0 gap-2">
            <span className="max-w-full shrink-0 truncate text-foreground">
              {title}
            </span>
            {named ? (
              <span className="truncate text-subtle">{said}</span>
            ) : null}
          </span>
        )}
      </span>
      <span className={`${AT.failed} text-right whitespace-nowrap text-danger`}>
        {row.failed ? `${formatCount(row.failed)} failed` : null}
      </span>
      <span className={`${AT.took} ${NUMBER} text-subtle`}>
        {clocked(row.end - row.start)}
      </span>
      <span className={`${AT.cost} ${NUMBER} text-foreground`}>
        {formatMoney(row.cost)}
      </span>
    </li>
  )
}

/** Every model it used, dearest first, and the name of the first. */
function Models({ lanes, ledger }: { lanes: number[]; ledger: Ledger }) {
  return (
    <span
      className={`${AT.models} flex min-w-0 items-center gap-2 text-mono-caption @min-[60rem]:pr-4`}
    >
      <span aria-hidden className={`size-2 shrink-0 ${fillOf(lanes[0])}`} />
      <span className="truncate">{ledger.models[lanes[0]]?.name}</span>
      {lanes.length > 1 ? (
        <span className="shrink-0 text-subtle">+{lanes.length - 1}</span>
      ) : null}
    </span>
  )
}
