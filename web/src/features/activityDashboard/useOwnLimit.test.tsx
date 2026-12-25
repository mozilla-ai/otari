import { screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { OwnSpendCeiling } from "@/client"
import { jsonResponse, operatorContext, renderPage } from "@/tests/activity"
import { organizationMember, ownSpendCeiling } from "@/tests/fixtures"
import { useOwnLimit } from "./useOwnLimit"

const ME = organizationMember({ organization_member_id: "om-1" })
const HOUR = 3_600_000

function api(ceiling: Partial<OwnSpendCeiling>) {
  const data = [ownSpendCeiling({ scope_id: "om-1", ...ceiling })]
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const path = String(input).split("?")[0]
    if (path.endsWith("/organizations/me")) return operatorContext()
    if (path.endsWith("/members")) {
      return jsonResponse({ data: [ME], count: 1, total: 1 })
    }
    if (path.includes("/spend-ceilings")) {
      return jsonResponse({ data, count: 1, total: 1 })
    }
    return jsonResponse([])
  })
}

function Shown() {
  const { limit } = useOwnLimit()
  return limit?.label ? <p>{JSON.stringify(limit)}</p> : null
}

async function limit() {
  renderPage(<Shown />, "/")
  return JSON.parse((await screen.findByText(/label/)).textContent ?? "")
}

afterEach(() => vi.restoreAllMocks())

describe("useOwnLimit", () => {
  it("holds a monthly limit against what the gateway counted", async () => {
    api({
      max_budget: 100,
      current_spend: 95,
      reset_alignment: "calendar_month",
      period_end: new Date(Date.now() + HOUR).toISOString(),
    })
    expect((await limit()).monthly).toEqual({ max: 100, spent: 95 })
  })

  it("starts over once the month it counted has ended", async () => {
    api({
      max_budget: 100,
      current_spend: 95,
      reset_alignment: "calendar_month",
      period_end: new Date(Date.now() - HOUR).toISOString(),
    })
    expect((await limit()).monthly).toEqual({ max: 100, spent: 0 })
  })

  it("names a limit over any thirty days without holding the month to it", async () => {
    api({
      max_budget: 100,
      current_spend: 95,
      reset_alignment: null,
      budget_duration_sec: 30 * 86_400,
    })
    const { label, monthly } = await limit()
    expect(label).toBe("$100 a month")
    expect(monthly).toBeNull()
  })
})
