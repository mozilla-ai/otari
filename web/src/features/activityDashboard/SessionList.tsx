import { Link } from "@tanstack/react-router"
import { Fragment, type ReactNode, useState } from "react"
import { HarnessMark } from "@/shared/components/marks/BrandMark"
import {
  formatCount,
  formatMoney,
  formatTokensCompact,
} from "@/shared/helpers/format"
import { Blank } from "./Figure"
import { fillOf } from "./lanes"
import type { Ledger } from "./ledger"
import { nameOf, type SessionDay, type SessionRow, traceOf } from "./sessions"
import { clock, dayName } from "./time"
import { clocked, counted } from "./words"

/** Rows of the first day to begin with, and of each one after it. */
const FIRST = 12
const THEN = 6
const MORE = 50
const DAYS = 7

const ROW =
  "grid grid-cols-[5.5rem_minmax(0,1fr)_4.5rem] items-center px-(--pad) @min-[60rem]:grid-cols-[6rem_minmax(0,1fr)_11rem_14rem_5rem_6rem_4rem_6rem]"
const WIDE = "hidden @min-[60rem]:block"
const NUMBER = "text-right text-mono-caption tabular-nums"

const Head = () => (
  <div
    aria-hidden
    className={`${ROW} h-10 border-b border-border text-caption text-subtle`}
  >
    <span>Started</span>
    <span>Repo</span>
    <span className={WIDE}>Agent</span>
    <span className={WIDE}>Model</span>
    <span className={WIDE}>Took</span>
    <span className={`${WIDE} text-right`}>Tokens</span>
    <span className={`${WIDE} text-right`}>Failed</span>
    <span className="text-right">Cost</span>
  </div>
)

const REPOS = ["w-40", "w-52", "w-32", "w-44", "w-36", "w-48", "w-28", "w-56"]

/** The list with room for a screen of it. */
export const SessionListLoading = () => (
  <section className="@container">
    <Head />
    <div data-stands>
      <div
        className={`${ROW} h-10 border-b border-border bg-surface-alt text-caption`}
      >
        <Blank className="w-10" />
        <Blank className="w-20" />
        <Blank className="w-12 justify-self-end @min-[60rem]:col-start-8" />
      </div>
      {REPOS.map((repo) => (
        <div
          key={repo}
          className={`${ROW} h-10 border-b border-border-subtle text-caption last:border-border pointer-coarse:h-11`}
        >
          <Blank className="w-12" />
          <Blank className={repo} />
          {["w-20", "w-28", "w-8", "w-10", ""].map((wide, i) => (
            <span key={wide} className={`${WIDE} ${i > 2 ? "text-right" : ""}`}>
              {wide ? <Blank className={wide} /> : null}
            </span>
          ))}
          <Blank className="w-10 justify-self-end" />
        </div>
      ))}
    </div>
  </section>
)

export function SessionList({
  ledger,
  days,
  now,
}: {
  ledger: Ledger
  days: SessionDay[]
  now: number
}) {
  const [asked, setAsked] = useState<ReadonlyMap<number, number>>(new Map())
  const [shownDays, setShownDays] = useState(DAYS)
  if (days.length === 0) {
    return (
      <p className="border-b border-border px-(--pad) py-10 text-caption">
        Nothing ran in this view.
      </p>
    )
  }
  return (
    <section aria-label="Sessions" className="@container">
      <Head />
      <div data-arrives>
        {days.slice(0, shownDays).map(({ day, rows, ...sum }, i) => {
          const shown = (i ? THEN : FIRST) + (asked.get(day) ?? 0)
          const left = rows.length - shown
          const name = dayName(day, now)
          return (
            <Fragment key={day}>
              <div
                className={`${ROW} h-10 border-b border-border bg-surface-alt text-caption`}
              >
                <span className="text-foreground">{name}</span>
                <span>{counted(rows.length, "session", "sessions")}</span>
                <span className={WIDE} />
                <span className={WIDE} />
                <span className={WIDE} />
                <span className={`${WIDE} ${NUMBER}`}>
                  {formatTokensCompact(sum.tokens)}
                </span>
                <span className={`${WIDE} ${NUMBER}`}>
                  {sum.failed ? formatCount(sum.failed) : ""}
                </span>
                <span className={`${NUMBER} text-foreground`}>
                  {formatMoney(sum.cost)}
                </span>
              </div>
              <ul aria-label={name}>
                {rows.slice(0, shown).map((row) => (
                  <Row key={row.key} row={row} ledger={ledger} />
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
      className={`${ROW} h-10 w-full border-b border-border text-left text-caption hover:bg-surface-alt hover:text-foreground focus-visible:otari-focus-ring-inset pointer-coarse:h-11`}
    >
      <span className="col-start-2">{children}</span>
    </button>
  )
}

function Row({ row, ledger }: { row: SessionRow; ledger: Ledger }) {
  const { models, agents } = ledger
  const agent = agents[row.agent]
  const model = models[row.models[0]]
  const [title, more] = nameOf(row, ledger)
  return (
    <li
      className={`${ROW} group relative h-10 border-b border-border-subtle text-caption last:border-border hover:bg-surface-alt has-focus-visible:bg-surface-alt pointer-coarse:h-11`}
    >
      <Link
        to="/traces"
        search={traceOf(row, ledger)}
        aria-label={`${title}, ${clock(row.start)}, ${formatMoney(row.cost)}, open in Traces`}
        className="absolute inset-0 focus-visible:otari-focus-ring-inset"
      />
      <span className="text-mono-caption text-subtle">{clock(row.start)}</span>
      <span className="flex min-w-0 gap-2.5 pr-4">
        {row.repo || row.name ? (
          <span className="shrink-0 truncate text-foreground max-w-full">
            {title}
          </span>
        ) : (
          <>
            <span className="text-subtle @max-[60rem]:hidden">No repo</span>
            <span className="truncate text-foreground @min-[60rem]:hidden">
              {agent?.name}
            </span>
          </>
        )}
        <span title={more} className="truncate">
          {more}
        </span>
      </span>
      <span className="hidden min-w-0 items-center gap-2 pr-3 text-foreground @min-[60rem]:flex">
        <HarnessMark harness={agent?.id ?? null} step={14} />
        <span className="truncate">{agent?.name}</span>
      </span>
      <span className="hidden min-w-0 items-center gap-2.5 pr-3 @min-[60rem]:flex">
        <span
          aria-hidden
          className={`size-2 shrink-0 ${fillOf(row.models[0])}`}
        />
        <span
          title={model?.name}
          className="truncate text-mono-caption text-foreground"
        >
          {model?.name}
        </span>
        {row.models.length > 1 ? (
          <span className="shrink-0 text-mono-caption text-subtle">
            +{row.models.length - 1}
          </span>
        ) : null}
      </span>
      <span className={`${WIDE} text-mono-caption`}>
        {clocked(row.end - row.start)}
      </span>
      <span className={`${WIDE} ${NUMBER}`}>
        {formatTokensCompact(row.tokens)}
      </span>
      <span className={`${WIDE} ${NUMBER} text-foreground`}>
        {row.failed ? formatCount(row.failed) : ""}
      </span>
      <span className={`${NUMBER} text-foreground`}>
        {formatMoney(row.cost)}
      </span>
    </li>
  )
}
