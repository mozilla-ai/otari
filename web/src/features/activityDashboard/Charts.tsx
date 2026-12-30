import { type ComponentProps, type ReactNode, use, useState } from "react"
import { ArrivalContext } from "./arrival"
import { Bands } from "./Bands"
import { Breakdown } from "./Breakdown"
import { fillOf } from "./lanes"
import { MOST, type Rows } from "./lastVisit"
import type { Bin, Share, Slowest } from "./ledger"
import { FailedChart, TimeChart, TokensChart } from "./SmallCharts"
import { SpendChart } from "./SpendChart"

type Spend = Omit<ComponentProps<typeof SpendChart>, "lit" | "pointing">

/**
 * The four charts and the lists beside them. What is pointed at is kept here,
 * under everything that has to count calls, so a hover counts none.
 */
export function Charts({
  whole,
  slowest,
  failedBefore,
  onPick,
  shares,
  room,
  model,
  onModel,
  money,
  beside,
  ...spend
}: Spend & {
  whole: Bin
  slowest: Slowest
  failedBefore: { name: string; failed: number } | null
  onPick: (bin: number) => void
  /** Of each model. */
  shares: Share[]
  room: Rows
  /** The model that was picked, or -1. */
  model: number
  onModel: (lane: number) => void
  /** The figures over the main chart. */
  money: ReactNode
  /** Under the models. */
  beside: ReactNode
}) {
  const [bin, setBin] = useState(-1)
  const [lit, setLit] = useState(-1)
  const { period, bins, now, ledger } = spend
  const arrival = use(ArrivalContext)
  const onPoint = (next: number) => {
    if (next >= 0) arrival?.hurry()
    setBin(next)
  }
  const pointing = { bin, onPoint, onPick }
  // With nothing pointed at, the small ones stay on the bin that was picked.
  const small = {
    ...{ period, bins, whole, now },
    pointing: { ...pointing, bin: bin >= 0 ? bin : spend.picked },
  }
  return (
    <Bands
      main={
        <>
          {money}
          <SpendChart {...spend} lit={lit} pointing={pointing} />
        </>
      }
      beside={
        <>
          <Breakdown
            title="Models"
            lanes={ledger.models}
            shares={shares}
            most={MOST.models}
            room={room}
            picked={model}
            onPick={onModel}
            onLight={setLit}
            mark={({ lane }) => ({
              icon: (
                <span
                  aria-hidden
                  className={`size-2 shrink-0 ${fillOf(lane)}`}
                />
              ),
              bar: fillOf(lane),
            })}
          />
          {beside}
        </>
      }
      small={
        <>
          <TokensChart {...small} />
          <TimeChart {...small} slowest={slowest} />
          <FailedChart {...small} before={failedBefore} />
        </>
      }
    />
  )
}
