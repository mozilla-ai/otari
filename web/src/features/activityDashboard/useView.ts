import { useNavigate, useRouter, useSearch } from "@tanstack/react-router"
import type { DashboardSearch } from "@/shared/helpers/search"
import { type PeriodId, periodsOf } from "./period"

export interface View {
  period: PeriodId
  /** Keys of lanes, or empty for all of them. */
  model: string
  agent: string
  /** When the one bin that is shown alone begins, or NaN. */
  at: number
}

const first = (value: string | string[] | undefined) =>
  (Array.isArray(value) ? value[0] : value) ?? ""

/** What the page shows, kept in its address, so it can be sent and gone back from. */
export function useView(held: number): [View, (next: Partial<View>) => void] {
  const router = useRouter()
  const navigate = useNavigate()
  const search = useSearch({ strict: false }) as DashboardSearch
  const period = periodsOf(held).find(
    ({ value }) => value === first(search.show),
  )
  const view: View = {
    period: period?.value ?? "month",
    model: first(search.model),
    agent: first(search.agent),
    at: Date.parse(first(search.at)),
  }
  const go = (next: Partial<View>) => {
    if (router.state.location.pathname !== "/") return
    const { period, model, agent, at } = { ...view, ...next }
    void navigate({
      to: ".",
      search: (was) => ({
        ...(was as DashboardSearch),
        period: undefined,
        show: period === "month" ? undefined : period,
        model: model || undefined,
        agent: agent || undefined,
        at: Number.isNaN(at) ? undefined : new Date(at).toISOString(),
      }),
      replace: true,
      resetScroll: false,
    })
  }
  return [view, go]
}
