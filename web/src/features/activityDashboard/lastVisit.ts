import { useEffect } from "react"
import {
  readRememberedChoice,
  rememberChoice,
} from "@/shared/helpers/rememberedChoice"
import type { Share } from "./ledger"
import { type PeriodId, USUALLY_HELD } from "./period"

/** How many rows a list has, and whether a line under them counts more. */
export interface Rows {
  rows: number
  hasMore: boolean
}

const keyOf = (period: PeriodId) => `otari.activity.rows.${period}`
const FIRST_VISIT = "4 2"

/** Rows each list shows before it counts the rest: as many as stand beside the graph. */
export const MOST = { models: 4, agents: 3 }

export const rowsOf = (shares: Share[], most: number): Rows => ({
  rows: Math.min(most, shares.length),
  hasMore: shares.length > most,
})
const worded = ({ rows, hasMore }: Rows) => `${rows}${hasMore ? "+" : ""}`

const HELD = "otari.activity.held"

/** Kept for the next visit, so the page takes the room it will need before it is read. */
export function useRemember(
  period: PeriodId,
  held: number,
  [models, agents]: [Rows, Rows],
) {
  const said = `${worded(models)} ${worded(agents)}`
  useEffect(() => rememberChoice(keyOf(period), said), [period, said])
  useEffect(() => rememberChoice(HELD, String(held)), [held])
}

export function lastHeld(): number {
  const isDays = (value: string) => /^[1-9]\d?$/.test(value)
  return Number(readRememberedChoice(HELD, isDays) ?? USUALLY_HELD)
}

export function lastRows(period: PeriodId): [models: Rows, agents: Rows] {
  const isRows = (value: string) => /^[0-4]\+? [0-3]\+?$/.test(value)
  const said = readRememberedChoice(keyOf(period), isRows) ?? FIRST_VISIT
  const [models, agents] = said.split(" ").map((one) => ({
    rows: Number(one[0]),
    hasMore: one.endsWith("+"),
  }))
  return [models, agents]
}
