import { cleanup, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { OwnSpendCeiling } from "@/client"
import { jsonResponse, operatorContext, renderPage } from "@/tests/activity"
import { organizationMember, ownSpendCeiling } from "@/tests/fixtures"
import { useOwnLimit } from "./useOwnLimit"

const ME = organizationMember({
  organization_member_id: "om-1",
  workspaces: [
    {
      workspace_id: "ws-core",
      workspace_member_id: "wm-core",
      workspace_name: "Core",
      role: "member",
    },
  ],
})
const HOUR = 3_600_000

function api(...ceilings: Partial<OwnSpendCeiling>[]) {
  const data = ceilings.map((one) =>
    ownSpendCeiling({ scope_id: "om-1", ...one }),
  )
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
  return limit?.label || limit?.nearer ? <p>{JSON.stringify(limit)}</p> : null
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

  it("names a workspace's limit apart, and holds only theirs against the page", async () => {
    const core = {
      scope_type: "workspace_member",
      scope_id: "wm-core",
      max_budget: 50,
      current_spend: 45,
      reset_alignment: "calendar_month",
    } as const
    api(core)
    expect(await limit()).toMatchObject({
      label: null,
      nearer: "$50.00 a month in Core",
      monthly: null,
    })
    cleanup()
    api(core, {
      max_budget: 200,
      current_spend: 60,
      reset_alignment: "calendar_month",
    })
    expect(await limit()).toMatchObject({
      label: "$200 a month",
      nearer: "$50.00 a month in Core",
      monthly: { max: 200, spent: 60 },
    })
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
