import { act, fireEvent, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { API_ROOT } from "@/shared/api/client"
import { jsonResponse, operatorContext, renderPage } from "@/tests/activity"
import { organizationMember, SURFACES, usageTotals } from "@/tests/fixtures"
import { testActivity } from "@/tests/traceActivity"
import { ActivityIndex } from "./ActivityIndex"
import { newActivity, swapActivity } from "./newActivity"

function api() {
  const paths: string[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const path = String(input).replace(API_ROOT, "").split("?")[0]
    paths.push(path)
    if (path.endsWith("/traces/activity"))
      return jsonResponse(
        testActivity({
          sessions: [
            { id: "a", calls: [{ at: Date.now() - 3_600_000, cost: 1 }] },
          ],
        }),
      )
    if (path === "/organizations/me") return operatorContext()
    if (path === "/organizations/me/members") {
      const data = [organizationMember({ organization_member_id: "om-1" })]
      return jsonResponse({ data, count: 1, total: 1 })
    }
    if (path === "/models") return jsonResponse({ object: "list", data: [] })
    if (path === "/catalog/models") return jsonResponse({ models: [] })
    if (path === "/providers") return jsonResponse({ providers: [] })
    if (path.endsWith("/usage/cost")) return jsonResponse({ cost: 0 })
    if (path.endsWith("/usage/summary"))
      return jsonResponse({
        totals: usageTotals({ cost: 0, request_count: 0 }),
        series: [],
        by_user: [],
        by_api_key: [],
        by_model: [],
        errors_by_status_code: [],
      })
    if (path.endsWith("/traces/count")) return jsonResponse({ count: 0 })
    return jsonResponse([])
  })
  return paths
}

const show = () =>
  renderPage(<ActivityIndex />, "/", { surfaces: [...SURFACES, "traces"] })

const current = () => screen.findByRole("heading", { name: "Activity" })
const dashboard = () => screen.findByRole("slider", { name: /^Spent/ })

afterEach(async () => {
  if (newActivity()) await act(swapActivity)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe("ActivityIndex", () => {
  it("is the current page, which asks for nothing the new one needs", async () => {
    const paths = api()
    show()
    await current()
    expect(paths.filter((path) => path.endsWith("/activity"))).toEqual([])
    expect(screen.queryByRole("slider")).not.toBeInTheDocument()
  })

  it("is the new page from one N to the next, and still is on coming back", async () => {
    api()
    const { unmount } = show()
    await current()
    fireEvent.keyDown(document.body, { key: "n" })
    await dashboard()

    unmount()
    show()
    await dashboard()

    fireEvent.keyDown(document.body, { key: "N", shiftKey: true })
    await current()
    expect(screen.queryByRole("slider")).not.toBeInTheDocument()
  })

  it("is the current page after two of them, however long the new one's code takes", async () => {
    api()
    show()
    await current()
    fireEvent.keyDown(document.body, { key: "n" })
    fireEvent.keyDown(document.body, { key: "n" })
    await act(async () => {
      await import("./DashboardPage")
    })
    expect(newActivity()).toBeNull()

    fireEvent.keyDown(document.body, { key: "n" })
    await dashboard()
  })

  it.each([
    ["with Command", { metaKey: true }],
    ["with Control", { ctrlKey: true }],
    ["held down", { repeat: true }],
  ])("leaves an N %s alone", async (_, init) => {
    api()
    show()
    await current()
    fireEvent.keyDown(document.body, { key: "n", ...init })
    await act(async () => {})
    expect(newActivity()).toBeNull()
  })

  it("leaves an N alone where it is typed, and hears it on a picked period", async () => {
    api()
    show()
    await current()
    const box = document.body.appendChild(document.createElement("input"))
    fireEvent.keyDown(box, { key: "n" })
    await act(async () => {})
    expect(newActivity()).toBeNull()

    box.type = "radio"
    fireEvent.keyDown(box, { key: "n" })
    await dashboard()
    box.remove()
  })
})
