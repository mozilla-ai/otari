import { formatMoney } from "@/shared/helpers/format"
import { extraLabel, formatExtra } from "./routing"

/** What a request cost over its first choice's rates, in warning ink on the figure only. */
export function ExtraCost({
  value,
  firstChoice,
  className = "",
}: {
  value: number
  /** The first choice's provider, which the spoken label names. */
  firstChoice: string | null
  className?: string
}) {
  return (
    <span
      className={`text-mono-caption text-warning ${className}`}
      title={`Included in the cost: ${formatMoney(value)} above ${
        firstChoice ? `${firstChoice}'s` : "the first choice's"
      } rates`}
    >
      <span aria-hidden="true">{formatExtra(value)}</span>
      <span className="sr-only">{extraLabel(value, firstChoice)}</span>
    </span>
  )
}
