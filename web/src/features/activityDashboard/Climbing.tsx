import { formatUsd } from "@/shared/helpers/format"
import { useDrawn } from "./arrival"
import { type Curve, totalAt } from "./SpendChart"

/** What was spent, read off the end of the line while the line is drawn. */
export function Climbing({ curve }: { curve: Curve }) {
  const { isWhole, front } = useDrawn()
  const [place, spent] = curve[curve.length - 1]
  if (isWhole) return formatUsd(spent)
  return (
    <>
      <span aria-hidden>{formatUsd(totalAt(curve, place * front))}</span>
      <span className="sr-only">{formatUsd(spent)}</span>
    </>
  )
}
