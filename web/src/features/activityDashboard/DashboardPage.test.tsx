import { act, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { OrganizationMember, TraceActivity } from "@/client"
import { API_ROOT } from "@/shared/api/client"
import { jsonResponse, operatorContext, renderPage } from "@/tests/activity"
import { organizationMember, SURFACES, usageTotals } from "@/tests/fixtures"
import { testActivity } from "@/tests/traceActivity"
import { DashboardPage } from "./DashboardPage"
import { DAY } from "./time"

const recorded = () =>
  testActivity({
    sessions: [{ id: "a", calls: [{ at: Date.now() - 3_600_000, cost: 1 }] }],
  })

interface Api {
  /** Answers each read in turn, the last one repeating. */
  answers?: (TraceActivity | Error | "never")[]
  members?: OrganizationMember[] | "refused"
}

const ME = organizationMember({ organization_member_id: "om-1" })

function api({ answers = [recorded()], members = [ME] }: Api = {}) {
  const reads: string[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    const path = url.replace(API_ROOT, "").split("?")[0]
    if (path.endsWith("/traces/activity")) {
      reads.push(url)
      const next = answers[Math.min(reads.length, answers.length) - 1]
      if (next === "never") return new Promise<Response>(() => {})
      return next instanceof Error
        ? jsonResponse({ detail: next.message }, 500)
        : jsonResponse(next)
    }
    if (path === "/organizations/me") return operatorContext()
    if (path === "/organizations/me/members") {
      if (members === "refused") return jsonResponse({ detail: "No" }, 403)
      const count = members.length
      return jsonResponse({ data: members, count, total: count })
    }
    if (path === "/models") return jsonResponse({ object: "list", data: [] })
    if (path === "/catalog/models") return jsonResponse({ models: [] })
    if (path === "/providers") return jsonResponse({ providers: [] })
    if (path.endsWith("/usage/cost")) return jsonResponse({ cost: 0 })
    if (path.endsWith("/usage/summary")) {
      return jsonResponse({
        totals: usageTotals({ cost: 0, request_count: 0 }),
        series: [],
        by_user: [],
        by_api_key: [],
        by_model: [],
        errors_by_status_code: [],
      })
    }
    if (path.endsWith("/traces/count")) return jsonResponse({ count: 0 })
    return jsonResponse([])
  })
  return reads
}

const show = (surfaces = [...SURFACES, "traces"]) =>
  renderPage(<DashboardPage />, "/", { surfaces })

const DASHBOARD = { name: /^Spent/ }

// The dashboard's loading state has the same heading.
const oldHome = () =>
  waitFor(() => {
    expect(
      screen.getByRole("heading", { name: "Activity" }),
    ).toBeInTheDocument()
    expect(screen.queryByText("Loading your calls")).not.toBeInTheDocument()
    expect(screen.queryByRole("slider", DASHBOARD)).not.toBeInTheDocument()
  })
const chart = () => screen.findByRole("slider", DASHBOARD)

// Well inside a day and a month, for what ran an hour ago to be of both.
beforeEach(() => {
  vi.setSystemTime(new Date(2026, 5, 17, 15, 20))
})
afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("DashboardPage", () => {
  it("shows neither page while it loads", async () => {
    const reads = api({ answers: ["never"] })
    show()
    await waitFor(() => expect(reads).toHaveLength(1))
    expect(screen.getByRole("status")).toHaveTextContent("Loading")
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("shows what the caller's own agents did", async () => {
    const reads = api()
    show()
    expect(await chart()).toBeInTheDocument()
    expect(reads[0]).toContain("user_id=33333333-3333-3333-3333-333333333333")
    // An operator too: the deployment's own route adds every organization up.
    expect(reads[0]).toContain("/organizations/me/traces/activity?")
  })

  it("draws itself in after a wait, and is whole at once where the period changes", async () => {
    api()
    show()
    const line = await chart()
    expect(line.closest("[data-arriving]")).not.toBeNull()
    expect(screen.queryByText("Loading your calls")).not.toBeInTheDocument()
    // What was spent is said whole while its figure climbs.
    expect(line).toHaveAttribute("aria-valuetext", "$1.00 so far")
    await userEvent.click(screen.getByText("7 days"))
    const next = await chart()
    expect(next.closest("[data-arriving]")).toBeNull()
    expect(next.querySelector("[data-uncovers]")).toBeNull()
  })

  it("shows another period, and only the model that was picked", async () => {
    const at = Date.now() - 1000
    const activity = testActivity({
      sessions: [
        { id: "a", calls: [{ at, cost: 4, model: "big" }] },
        { id: "b", calls: [{ at, cost: 1, model: "small" }] },
      ],
    })
    api({ answers: [activity] })
    show()
    expect(await chart()).toHaveAttribute("aria-valuetext", "$5.00 so far")
    await userEvent.click(screen.getByText("7 days"))
    expect(screen.getByRole("radio", { name: "7 days" })).toBeChecked()

    await userEvent.click(screen.getByRole("button", { name: /^small/ }))
    expect(await chart()).toHaveAttribute("aria-valuetext", "$1.00 so far")
    expect(screen.getByRole("button", { name: /^big/ })).toBeVisible()
    expect(screen.getByText("1 of 2 sessions")).toBeVisible()
    await userEvent.keyboard("{Escape}")
    expect(await chart()).toHaveAttribute("aria-valuetext", "$5.00 so far")
    expect(screen.queryByText("1 of 2 sessions")).not.toBeInTheDocument()
  })

  it("keeps to a model whose name gets longer as another like it comes", async () => {
    const at = Date.now() - 1000
    const one = { id: "a", calls: [{ at, cost: 4, model: "lab/big" }] }
    const two = { id: "b", calls: [{ at, cost: 1, model: "other/big" }] }
    api({
      answers: [
        testActivity({ sessions: [one], end: at }),
        testActivity({ sessions: [two], start: at }),
      ],
    })
    show()
    await chart()
    await userEvent.click(screen.getByRole("button", { name: /^big/ }))
    window.dispatchEvent(new Event("visibilitychange"))
    expect(await screen.findByText("1 of 2 sessions")).toBeVisible()
    expect(await chart()).toHaveAttribute("aria-valuetext", "$4.00 so far")
    expect(screen.getByRole("button", { name: /^other\/big/ })).toBeVisible()
  })

  it("holds the last days of a month against all of a shorter one", async () => {
    vi.setSystemTime(new Date(2026, 2, 31, 12))
    const calls = [
      { at: new Date(2026, 1, 28, 23).getTime(), cost: 3 },
      { at: Date.now() - 1000, cost: 1 },
    ]
    api({
      answers: [
        testActivity({
          start: new Date(2026, 0, 5).getTime(),
          sessions: [{ id: "a", calls }],
        }),
      ],
    })
    show()
    await chart()
    expect(screen.getByText("February by the 28th")).toBeVisible()
    expect(
      screen.getByRole("region", { name: "Failed calls" }),
    ).toHaveTextContent("By Feb 28")
  })

  it("points at no day of a month that is over", async () => {
    vi.useFakeTimers({
      toFake: ["Date", "setInterval", "clearInterval"],
      now: new Date(2026, 0, 31, 23, 59, 50),
    })
    api()
    show()
    const january = await chart()
    january.focus()
    await userEvent.keyboard("{End}")
    expect(january).toHaveAttribute("aria-valuenow", "31")
    act(() => {
      vi.advanceTimersByTime(30_000)
    })
    const february = await chart()
    expect(february).toHaveAttribute("aria-valuemax", "1")
    expect(february).not.toHaveAttribute("aria-valuenow", "31")
  })

  it("leaves the small charts on the day that was picked", async () => {
    const at = Date.now() - 1000
    const calls = (count: number) =>
      Array.from({ length: count }, () => ({ at, failed: true }))
    api({
      answers: [
        testActivity({
          sessions: [
            { id: "now", calls: calls(1) },
            { id: "then", calls: [{ at: at - DAY }, { at: at - DAY }] },
          ],
        }),
      ],
    })
    show()
    await chart()
    await userEvent.click(screen.getByText("7 days"))
    const failed = screen.getByRole("region", { name: "Failed calls" })
    const line = await chart()
    expect(failed).toHaveTextContent("Out of3")
    line.focus()
    await userEvent.keyboard("{ArrowLeft}{Enter}")
    act(() => line.blur())
    expect(failed).toHaveTextContent("Out of1Share100")
  })

  it("adds up most calls and the slowest to the model time, of a day too", async () => {
    const at = Date.now() - 1000
    const minutes = (...all: number[]) => all.map((one) => one * 60_000)
    api({
      answers: [
        testActivity({
          sessions: [
            {
              id: "now",
              calls: minutes(1, 1, 1, 1, 1, 1, 1, 1, 20).map((ms) => ({
                at,
                ms,
              })),
            },
            { id: "then", calls: [{ at: at - DAY, ms: 120_000 }] },
          ],
        }),
      ],
    })
    show()
    await chart()
    await userEvent.click(screen.getByText("7 days"))
    const time = screen.getByRole("region", { name: "Model time" })
    const line = await chart()
    expect(time).toHaveTextContent("Model time30mMost calls10mSlowest 10%20m")
    line.focus()
    await userEvent.keyboard("{ArrowLeft}{ArrowLeft}{Enter}")
    act(() => line.blur())
    expect(time).toHaveTextContent("Model time2mMost calls2mSlowest 10%None")
  })

  it("goes through the sessions of a day by key, dearest first", async () => {
    const at = Date.now() - 1000
    api({
      answers: [
        testActivity({
          sessions: [
            { id: "a", calls: [{ at, cost: 1, task: "acme/web@main" }] },
            { id: "b", calls: [{ at, cost: 4, task: "acme/api@fix-login" }] },
          ],
        }),
      ],
    })
    show()
    const line = await chart()
    line.focus()
    await userEvent.keyboard("{ArrowLeft}{ArrowUp}")
    expect(line.ariaValueText).toMatch(
      /^api fix-login, .+: \$4\.00, press Enter to open in Traces$/,
    )
    await userEvent.keyboard("{ArrowUp}{ArrowUp}")
    expect(line.ariaValueText).toMatch(/^web, .+: \$1\.00/)
    await userEvent.keyboard("{ArrowDown}{ArrowDown}")
    expect(line.ariaValueText).toMatch(/: \$5\.00, \$5\.00 so far$/)
  })

  it("says why it did not load, and reads it again on asking", async () => {
    api({ answers: [new Error("The sessions are unavailable"), recorded()] })
    show()
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The sessions are unavailable",
    )
    await userEvent.click(screen.getByRole("button", { name: "Try again" }))
    expect(await chart()).toBeInTheDocument()
  })

  it("keeps the page and says since when, where nothing newer can be read", async () => {
    api({ answers: [recorded(), new Error("No"), recorded()] })
    show()
    await chart()
    expect(screen.queryByText(/^Nothing newer than/)).not.toBeInTheDocument()
    const lookAgain = () => window.dispatchEvent(new Event("visibilitychange"))
    lookAgain()
    expect(await screen.findByText(/^Nothing newer than/)).toBeInTheDocument()
    expect(await chart()).toBeInTheDocument()
    lookAgain()
    await waitFor(() =>
      expect(screen.queryByText(/^Nothing newer than/)).not.toBeInTheDocument(),
    )
  })

  it("falls back to the old Home where traces are off", async () => {
    const reads = api()
    show(SURFACES)
    await oldHome()
    expect(reads).toHaveLength(0)
  })

  it.each([
    ["the roster is refused", "refused" as const],
    ["nobody on the roster is the caller", []],
  ])(
    "falls back to the old Home, and stays there, where %s",
    async (_, members) => {
      const reads = api({ members })
      show()
      await oldHome()
      const asked = vi.mocked(fetch).mock.calls.length
      await new Promise((settle) => setTimeout(settle, 100))
      expect(vi.mocked(fetch).mock.calls.length - asked).toBeLessThan(10)
      await oldHome()
      expect(reads).toHaveLength(0)
    },
  )

  it("falls back to the old Home where there are no calls", async () => {
    const reads = api({ answers: [testActivity()] })
    show()
    await oldHome()
    expect(reads).toHaveLength(1)
  })
})
