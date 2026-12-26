import type { ReactNode } from "react"
import {
  formatCount,
  formatMoney,
  formatTokensCompact,
} from "@/shared/helpers/format"
import { Blank } from "./Figure"
import type { Lane } from "./lanes"
import type { Rows } from "./lastVisit"
import type { Share } from "./ledger"

export const COLUMNS = "grid grid-cols-[minmax(0,1fr)_4rem_3.25rem_5rem]"

/** The way to every model's price, under the lists. */
export const COMPARE =
  "mt-auto w-fit text-caption underline decoration-border-strong underline-offset-4"

const ROW = "pt-1.5 pb-2.5"
/** Out to the walls, which is where the fill of a row ends. */
const WALLED =
  "-mx-(--pad) block w-[calc(100%+2*var(--pad))] px-(--pad) @min-[60rem]:-ml-(--in) @min-[60rem]:w-[calc(100%+var(--in)+var(--pad))] @min-[60rem]:pl-(--in)"
const LINE =
  "items-center text-mono-caption leading-6 text-muted tabular-nums [&>*]:text-right"
const REST = "flex justify-between pt-1 text-caption text-subtle"

const Head = ({ title }: { title: string }) => (
  <div
    aria-hidden
    className={`${COLUMNS} pb-1 text-caption text-subtle [&>*]:text-right`}
  >
    <span className="text-left! text-foreground">{title}</span>
    <span>Tokens</span>
    <span>Failed</span>
    <span>Cost</span>
  </div>
)

const NAMES = ["w-32", "w-36", "w-20", "w-28", "w-24"]

/** The list with its rows held open. */
export function BreakdownLoading({
  title,
  rows,
  hasMore,
}: Rows & { title: string }) {
  return (
    <section>
      <Head title={title} />
      {NAMES.slice(0, rows).map((name) => (
        <div key={name} className={ROW}>
          <span className={`${COLUMNS} ${LINE}`}>
            <span className="flex min-w-0 items-center gap-2.5 text-left!">
              <span className="size-2 shrink-0 bg-surface-subtle" />
              <Blank className={name} />
            </span>
            <span>
              <Blank className="w-9" />
            </span>
            <span>
              <Blank className="w-3" />
            </span>
            <span>
              <Blank className="w-12" />
            </span>
          </span>
          <span className="mt-1 block h-0.5 bg-border" />
        </div>
      ))}
      {hasMore ? (
        <p className={REST}>
          <Blank className="my-1 w-12" />
          <span className="text-mono-caption">&nbsp;</span>
        </p>
      ) : null}
    </section>
  )
}

/** Room for the rows a filter leaves out, so what is under them stays where it is. */
const Held = ({ rows, hasMore }: Rows) => (
  <div aria-hidden>
    {NAMES.slice(0, rows).map((name) => (
      <div key={name} className={ROW}>
        <span className={`block ${LINE}`}>&nbsp;</span>
        <span className="mt-1 block h-0.5" />
      </div>
    ))}
    {hasMore ? (
      <p className={REST}>
        <span className="text-mono-caption">&nbsp;</span>
      </p>
    ) : null}
  </div>
)

/** Who the cost went to. A row is also the filter to it. */
export function Breakdown({
  title,
  lanes,
  shares,
  most,
  room,
  picked,
  onPick,
  onLight,
  mark,
}: {
  title: string
  lanes: Lane[]
  shares: Share[]
  /** Rows before the rest are counted. */
  most: number
  /** The rows there are where nothing is filtered. */
  room: Rows
  /** The lane everything is filtered to, or -1. */
  picked: number
  onPick: (lane: number) => void
  onLight?: (lane: number) => void
  mark: (share: Share) => { icon: ReactNode; bar: string }
}) {
  // One that was picked is shown wherever it ranks, in place of the last.
  const isLower = shares.findIndex((one) => one.lane === picked) >= most
  const kept = isLower ? most - 1 : most
  const shown = shares.filter((one, i) => i < kept || one.lane === picked)
  const rest = shares.filter((one) => !shown.includes(one))
  const whole = Math.max(
    1e-9,
    shares.reduce((sum, one) => sum + one.cost, 0),
  )
  return (
    <section aria-label={title}>
      <Head title={title} />
      <ul onPointerLeave={() => onLight?.(-1)}>
        {shown.map((share) => {
          const { name } = lanes[share.lane]
          const { icon, bar } = mark(share)
          const isPicked = picked === share.lane
          return (
            <li key={share.lane}>
              <button
                type="button"
                aria-pressed={isPicked}
                aria-label={`${name}, ${formatMoney(share.cost)}, ${formatCount(share.failed)} failed`}
                onClick={() => onPick(isPicked ? -1 : share.lane)}
                onPointerEnter={() => onLight?.(share.lane)}
                onFocus={() => onLight?.(share.lane)}
                onBlur={() => onLight?.(-1)}
                className={`${ROW} ${WALLED} text-left hover:bg-surface-alt focus-visible:bg-surface-alt focus-visible:otari-focus-ring-inset ${picked >= 0 && !isPicked ? "opacity-45 transition-opacity hover:opacity-100" : ""}`}
              >
                <span data-arrives className={`${COLUMNS} ${LINE}`}>
                  <span className="flex min-w-0 items-center gap-2.5 text-left! text-foreground">
                    {icon}
                    <span title={name} className="truncate">
                      {name}
                    </span>
                  </span>
                  <span>{formatTokensCompact(share.tokens)}</span>
                  <span className={share.failed ? "text-foreground" : ""}>
                    {formatCount(share.failed)}
                  </span>
                  <span className="text-foreground">
                    {formatMoney(share.cost)}
                  </span>
                </span>
                <span aria-hidden className="mt-1 block h-0.5 bg-border">
                  <span
                    data-fills
                    className={`block h-full transition-[width] duration-200 ease-out motion-reduce:transition-none ${bar}`}
                    style={{
                      width: `${Math.max(0.5, (share.cost / whole) * 100)}%`,
                    }}
                  />
                </span>
              </button>
            </li>
          )
        })}
      </ul>
      {rest.length ? (
        <p data-arrives className={REST}>
          <span>{rest.length} more</span>
          <span className="text-mono-caption tabular-nums">
            {formatMoney(rest.reduce((sum, one) => sum + one.cost, 0))}
          </span>
        </p>
      ) : null}
      <Held
        rows={Math.max(0, room.rows - shown.length)}
        hasMore={room.hasMore && rest.length === 0}
      />
    </section>
  )
}
