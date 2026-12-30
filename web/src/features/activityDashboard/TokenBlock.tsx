import { Link } from "@tanstack/react-router"
import { type ComponentProps, Fragment } from "react"
import { Tooltip } from "@/design-system/overlays/Tooltip"
import { fillOf, inkOf } from "./lanes"
import type { Ledger } from "./ledger"
import { type SessionRow, traceOf } from "./sessions"
import { SQUARES, squaresOf, tokensOf } from "./tokenSize"

const STEP = 5
const SIDE = 4
const ALL = 14

interface Props {
  row: SessionRow
  ledger: Ledger
}

/** A session's size at a glance, and on hover the tokens each model took. */
export function TokenBlock({ row, ledger }: Props) {
  return (
    <Tooltip placement="bottom" content={<ByModel row={row} ledger={ledger} />}>
      {({ role: _, ...props }) => (
        // Over the row's own link, so it goes to the same place. That link is
        // the one the keyboard and a screen reader get, with these numbers in its name.
        <Link
          {...(props as unknown as ComponentProps<"a">)}
          to="/traces"
          search={traceOf(row, ledger)}
          tabIndex={-1}
          aria-hidden
          className="relative flex w-fit self-stretch"
        >
          <Block row={row} />
        </Link>
      )}
    </Tooltip>
  )
}

function ByModel({ row, ledger }: Props) {
  return (
    <span className="grid grid-cols-[auto_auto_auto] items-center gap-x-1.5 text-mono-micro leading-4 whitespace-nowrap">
      {tokensByModel(row).map(([lane, tokens]) => (
        <Fragment key={lane}>
          <span className={`size-1.5 ${fillOf(lane)}`} />
          <span>{ledger.models[lane]?.name ?? "Other"}</span>
          <span className="pl-1.5 text-right text-foreground tabular-nums">
            {tokensOf(tokens).join("")}
          </span>
        </Fragment>
      ))}
    </span>
  )
}

/** Each model lane that took any, most first. */
export const tokensByModel = (row: SessionRow) =>
  [...row.tokensByModel]
    .filter(([, tokens]) => tokens > 0)
    .sort((a, b) => b[1] - a[1])

function Block({ row }: { row: SessionRow }) {
  const lit = squaresOf(row.models, row.tokensByModel)
  const [figure, unit] = tokensOf(row.tokens)
  return (
    <span className="flex w-16 shrink-0 items-center justify-between">
      <svg
        aria-hidden
        width={ALL}
        height={ALL}
        shapeRendering="crispEdges"
        className="shrink-0"
      >
        {SQUARES.map(([column, up], i) => (
          <rect
            key={`${column}${up}`}
            x={column * STEP}
            y={ALL - SIDE - up * STEP}
            width={SIDE}
            height={SIDE}
            className={i < lit.length ? inkOf(lit[i]) : "fill-border-strong"}
          />
        ))}
      </svg>
      <span className="text-mono-caption text-foreground tabular-nums">
        {figure}
        <span className="text-subtle">{unit}</span>
      </span>
    </span>
  )
}
