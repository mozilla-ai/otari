import { Outlet } from "@tanstack/react-router"
import { act, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { Receipt, ReceiptDetail } from "@/client"
import { ReceiptsBreakdown } from "@/features/receipts/ReceiptsBreakdown"
import { API_ROOT } from "@/shared/api/client"
import { useSwitchOrganization } from "@/shared/api/organizations"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organization,
  organizationContext,
  receipt,
  receiptDetail,
  receiptSession,
  SURFACES,
  taskBudget,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

const FILTERS = {
  start_date: "2026-12-01T00:00:00Z",
  workspace_id: "ws-platform",
  user_id: "u-wei",
}

const DEAREST = receipt({ branch: "feat/receipts", cost: 4.2 })
const CHEAPER = receipt({
  repo: "acme/web",
  branch: "fix/typo",
  cost: 0.5,
  sessions: 1,
  requests: 4,
})

/** Answers both receipt reads; returns every URL asked. */
function mockApi({
  items = [DEAREST, CHEAPER],
  nextPage,
  list = "ok",
  more = "ok",
  detail = receiptDetail(),
  onBudgetPut,
}: {
  items?: Receipt[]
  /** What `skip=100` answers; its presence makes the first page say more follows. */
  nextPage?: Receipt[]
  list?: "ok" | "refused"
  /** Whether the read of `skip=100` is answered. */
  more?: "ok" | "refused"
  detail?: ReceiptDetail
  /** Answers `PUT .../receipts/budget`; the list is read again after it. */
  onBudgetPut?: (url: URL, body: unknown) => void
} = {}) {
  const asked: URL[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = new URL(String(input), "http://test")
    asked.push(url)
    const path = String(input).slice(API_ROOT.length).split("?")[0]
    if (path === "/organizations/me")
      return Response.json(organizationContext())
    if (path === "/organizations/me/receipts") {
      if (
        list === "refused" ||
        (more === "refused" && url.searchParams.get("skip") === "100")
      ) {
        return Response.json({ detail: "boom" }, { status: 403 })
      }
      return url.searchParams.get("skip") === "100"
        ? Response.json({
            start: "",
            end: "",
            items: nextPage ?? [],
            has_more: false,
          })
        : Response.json({
            start: "",
            end: "",
            items,
            has_more: nextPage !== undefined,
          })
    }
    if (path === "/organizations/me/receipts/budget") {
      onBudgetPut?.(url, JSON.parse(String(init?.body)))
      return Response.json({})
    }
    if (path === "/organizations/me/receipts/detail") {
      return Response.json(detail)
    }
    return Response.json({ detail: `unmocked ${path}` }, { status: 500 })
  })
  return asked
}

async function renderBreakdown(
  isEnabled = true,
  surfaces = [...SURFACES, "traces"],
) {
  await renderWithRouter(
    <ReceiptsBreakdown
      filters={FILTERS}
      windowWords="in the last 7 days"
      isEnabled={isEnabled}
    />,
    {
      shell: (
        <Provider>
          <DeploymentProvider value={bootstrap({ surfaces: [...surfaces] })}>
            <Outlet />
          </DeploymentProvider>
        </Provider>
      ),
    },
  )
}

/**
 * The breakdown under a workspace selection a test can change from outside,
 * as a background fallback does. The other workspace's tasks never arrive,
 * so the first one's rows stay while it "loads", or arrive empty.
 */
async function renderSwitching(other: "loading" | "empty" = "loading") {
  const puts: URL[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = new URL(String(input), "http://test")
    const path = String(input).slice(API_ROOT.length).split("?")[0]
    if (path === "/organizations/me")
      return Response.json(organizationContext())
    if (path === "/organizations/me/receipts") {
      if (url.searchParams.get("workspace_id") === "ws-other")
        return other === "loading"
          ? new Promise<Response>(() => {})
          : Response.json({ start: "", end: "", items: [], has_more: false })
      return Response.json({
        start: "",
        end: "",
        items: [receipt({ budget: taskBudget() })],
        has_more: false,
      })
    }
    if (path === "/organizations/me/receipts/budget") {
      puts.push(url)
      return Response.json({})
    }
    if (path === "/organizations/me/switch")
      return Response.json(
        organizationContext({
          organization: organization({ id: "org-other" }),
        }),
      )
    return Response.json({ detail: `unmocked ${path}` }, { status: 500 })
  })
  let select: (workspace: string) => void = () => {}
  let enter: (organizationId: string) => void = () => {}
  function Switching() {
    const [workspace, setWorkspace] = useState(FILTERS.workspace_id)
    const switchOrganization = useSwitchOrganization()
    select = setWorkspace
    enter = switchOrganization.mutate
    return (
      <ReceiptsBreakdown
        filters={{ ...FILTERS, workspace_id: workspace }}
        windowWords="in the last 7 days"
      />
    )
  }
  await renderWithRouter(<Switching />, {
    shell: (
      <Provider>
        <DeploymentProvider
          value={bootstrap({ surfaces: [...SURFACES, "traces"] })}
        >
          <Outlet />
        </DeploymentProvider>
      </Provider>
    ),
  })
  return {
    puts,
    switchWorkspace: () => act(() => select("ws-other")),
    switchOrganization: () => act(() => enter("org-other")),
  }
}

afterEach(() => {
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe("ReceiptsBreakdown", () => {
  it("lists the branches in the order the server sends them", async () => {
    mockApi()
    await renderBreakdown()

    const table = await screen.findByRole("grid", { name: "Spend by task" })
    await within(table).findByText("feat/receipts")
    const rows = within(table).getAllByRole("row").slice(1)
    expect(
      rows.map((row) => within(row).getByRole("rowheader").textContent),
    ).toEqual(["feat/receiptsacme/api", "fix/typoacme/web"])
    expect(within(rows[0]).getByText("$4.20")).toBeVisible()
    expect(within(rows[1]).getByText("$0.50")).toBeVisible()
  })

  it("asks for the window, workspace and person it was given", async () => {
    const asked = mockApi()
    await renderBreakdown()
    await screen.findByText("feat/receipts")

    const list = asked.find((url) => url.pathname.endsWith("/receipts"))
    expect(list?.searchParams.get("start_date")).toBe(FILTERS.start_date)
    expect(list?.searchParams.get("workspace_id")).toBe("ws-platform")
    expect(list?.searchParams.get("user_id")).toBe("u-wei")
    expect(list?.searchParams.has("end_date")).toBe(false)
  })

  it("opens a row's cost by model and by session, and links the session's trace", async () => {
    const asked = mockApi()
    await renderBreakdown()
    const user = userEvent.setup()

    await user.click(await screen.findByText("feat/receipts"))

    const byModel = await screen.findByRole("grid", {
      name: "Cost of feat/receipts by model",
    })
    await within(byModel).findByText("claude-opus-5")
    expect(within(byModel).getByText("claude-haiku-5")).toBeVisible()
    expect(within(byModel).getByText("$3.50")).toBeVisible()

    const bySession = screen.getByRole("grid", {
      name: "Cost of feat/receipts by session",
    })
    expect(within(bySession).getByText("wei@example.com")).toBeVisible()
    const link = within(bySession).getByRole("link", {
      name: /^Open the .+ session in Traces$/,
    })
    const href = new URL(link.getAttribute("href") ?? "", "http://test")
    expect(href.pathname).toBe("/traces")
    expect(href.searchParams.get("peek")).toBe("trace-1")

    const detail = asked.find((url) => url.pathname.endsWith("/detail"))
    expect(detail?.searchParams.get("repo")).toBe("acme/api")
    expect(detail?.searchParams.get("branch")).toBe("feat/receipts")
    expect(detail?.searchParams.get("user_id")).toBe("u-wei")
  })

  it("keeps the session's cost and drops its link where traces are not published", async () => {
    mockApi()
    await renderBreakdown(true, SURFACES)
    const user = userEvent.setup()

    await user.click(await screen.findByText("feat/receipts"))

    const bySession = await screen.findByRole("grid", {
      name: "Cost of feat/receipts by session",
    })
    expect(within(bySession).getByText("wei@example.com")).toBeVisible()
    expect(within(bySession).queryByRole("link")).toBeNull()
  })

  it("links each model to the catalog searched for its name", async () => {
    mockApi()
    await renderBreakdown()

    await userEvent.setup().click(await screen.findByText("feat/receipts"))

    const byModel = await screen.findByRole("grid", {
      name: "Cost of feat/receipts by model",
    })
    const link = await within(byModel).findByRole("link", {
      name: "Find claude-opus-5 in Models",
    })
    const href = new URL(link.getAttribute("href") ?? "", "http://test")
    expect(href.pathname).toBe("/models")
    expect(href.searchParams.get("q")).toBe("claude-opus-5")
  })

  it("shows the model's name without a link where models are not published", async () => {
    mockApi()
    await renderBreakdown(
      true,
      SURFACES.filter((surface) => surface !== "models"),
    )

    await userEvent.setup().click(await screen.findByText("feat/receipts"))

    const byModel = await screen.findByRole("grid", {
      name: "Cost of feat/receipts by model",
    })
    expect(await within(byModel).findByText("claude-opus-5")).toBeVisible()
    expect(within(byModel).queryByRole("link")).toBeNull()
  })

  it("reads the next page of tasks when asked, and stops offering one after the last", async () => {
    const asked = mockApi({
      nextPage: [receipt({ repo: "acme/docs", branch: "docs/receipts" })],
    })
    await renderBreakdown()
    const user = userEvent.setup()
    await screen.findByText("feat/receipts")
    expect(screen.queryByText("docs/receipts")).toBeNull()

    await user.click(screen.getByRole("button", { name: "Show more tasks" }))

    expect(await screen.findByText("docs/receipts")).toBeVisible()
    expect(screen.getByText("feat/receipts")).toBeVisible()
    expect(screen.queryByRole("button", { name: "Show more tasks" })).toBeNull()
    const pages = asked.filter((url) => url.pathname.endsWith("/receipts"))
    expect(pages.map((url) => url.searchParams.get("skip"))).toEqual([
      "0",
      "100",
    ])
  })

  it("says so beside the kept tasks when the next page fails", async () => {
    mockApi({
      nextPage: [receipt({ repo: "acme/docs", branch: "docs/receipts" })],
      more: "refused",
    })
    await renderBreakdown()
    const user = userEvent.setup()
    await screen.findByText("feat/receipts")

    await user.click(screen.getByRole("button", { name: "Show more tasks" }))

    expect(await screen.findByText(/boom/)).toBeVisible()
    expect(screen.getByText("feat/receipts")).toBeVisible()
    expect(screen.getByRole("grid", { name: "Spend by task" })).toBeVisible()
  })

  it("clears that error when the retry succeeds", async () => {
    mockApi({
      nextPage: [receipt({ repo: "acme/docs", branch: "docs/receipts" })],
      more: "refused",
    })
    await renderBreakdown()
    const user = userEvent.setup()
    await screen.findByText("feat/receipts")
    await user.click(screen.getByRole("button", { name: "Show more tasks" }))
    await screen.findByText(/boom/)

    vi.restoreAllMocks()
    mockApi({
      nextPage: [receipt({ repo: "acme/docs", branch: "docs/receipts" })],
    })
    await user.click(screen.getByRole("button", { name: "Show more tasks" }))

    expect(await screen.findByText("docs/receipts")).toBeVisible()
    expect(screen.queryByText(/boom/)).toBeNull()
  })

  it("says when a detail table holds only the newest sessions or dearest models", async () => {
    mockApi({
      detail: receiptDetail({
        by_model: Array.from({ length: 100 }, (_, i) => ({
          model: `model-${i}`,
          cost: 1,
          requests: 1,
          tokens: 1,
        })),
        sessions: Array.from({ length: 200 }, (_, i) =>
          receiptSession({ trace_id: `trace-${i}` }),
        ),
      }),
    })
    await renderBreakdown()
    const user = userEvent.setup()

    await user.click(await screen.findByText("feat/receipts"))

    expect(
      await screen.findByText(/The 200 most recent sessions/),
    ).toBeVisible()
    expect(screen.getByText(/The 100 dearest models/)).toBeVisible()
  })

  it("adds no cap note to a detail below the caps", async () => {
    mockApi()
    await renderBreakdown()
    const user = userEvent.setup()

    await user.click(await screen.findByText("feat/receipts"))
    await screen.findByRole("grid", { name: "Cost of feat/receipts by model" })

    expect(screen.queryByText(/most recent sessions/)).toBeNull()
    expect(screen.queryByText(/dearest models/)).toBeNull()
  })

  it("offers no further page when the first holds every task", async () => {
    mockApi()
    await renderBreakdown()
    await screen.findByText("feat/receipts")

    expect(screen.queryByRole("button", { name: "Show more tasks" })).toBeNull()
  })

  it("closes the detail when the same row is pressed again", async () => {
    mockApi({
      detail: receiptDetail({ sessions: [receiptSession()] }),
    })
    await renderBreakdown()
    const user = userEvent.setup()

    await user.click(await screen.findByText("feat/receipts"))
    await screen.findByRole("grid", { name: "Cost of feat/receipts by model" })
    await user.click(screen.getAllByText("feat/receipts")[0])

    expect(
      screen.queryByRole("grid", { name: "Cost of feat/receipts by model" }),
    ).toBeNull()
  })

  it("shows how to turn receipts on when no session reported a branch", async () => {
    mockApi({ items: [] })
    await renderBreakdown()

    expect(
      await screen.findByText("No receipts in the last 7 days"),
    ).toBeVisible()
    expect(screen.getByText("otari receipts on")).toBeVisible()
    expect(screen.queryByRole("grid", { name: "Spend by task" })).toBeNull()
  })

  it("shows the error when the read fails", async () => {
    mockApi({ list: "refused" })
    await renderBreakdown()

    expect(await screen.findByText(/boom/)).toBeVisible()
    expect(screen.queryByRole("grid", { name: "Spend by task" })).toBeNull()
    expect(screen.queryByText(/No receipts/)).toBeNull()
  })

  it("reads nothing while a filter it needs is still unknown", async () => {
    const asked = mockApi()
    await renderBreakdown(false)
    await new Promise((resolve) => setTimeout(resolve, 50))

    expect(asked.filter((url) => url.pathname.includes("/receipts"))).toEqual(
      [],
    )
  })

  it("asks for each task's budget", async () => {
    const asked = mockApi()
    await renderBreakdown()
    await screen.findByText("feat/receipts")

    const list = asked.find((url) => url.pathname.endsWith("/receipts"))
    expect(list?.searchParams.get("with_budget")).toBe("true")
  })

  it("puts Your budget after Spent and shows each row's budget", async () => {
    mockApi({
      items: [
        receipt({ budget: taskBudget() }),
        receipt({ repo: "acme/web", branch: "fix/typo", cost: 0.5 }),
      ],
    })
    await renderBreakdown()

    const table = await screen.findByRole("grid", { name: "Spend by task" })
    await within(table).findByText("feat/receipts")
    expect(
      within(table)
        .getAllByRole("columnheader")
        .map((header) => header.textContent),
    ).toEqual([
      "Task",
      "Spent",
      "Your budget",
      "Sessions",
      "Requests",
      "Last activity",
      "Actions",
    ])
    const rows = within(table).getAllByRole("row").slice(1)
    expect(within(rows[0]).getByText(/\$1\.50 of \$5\.00/)).toBeVisible()
    expect(within(rows[1]).getByText("—")).toBeVisible()
  })

  it("offers the budget from the row menu only where the server gave a budget", async () => {
    mockApi({
      items: [
        receipt({ budget: taskBudget() }),
        receipt({ repo: "acme/web", branch: "fix/typo", budget: null }),
      ],
    })
    await renderBreakdown()

    await screen.findByText("feat/receipts")
    expect(
      screen.getByRole("button", { name: "Actions for feat/receipts" }),
    ).toBeVisible()
    expect(
      screen.queryByRole("button", { name: "Actions for fix/typo" }),
    ).toBeNull()
  })

  it("keeps the budget out of the row's detail", async () => {
    mockApi({ items: [receipt({ budget: taskBudget() })] })
    await renderBreakdown()

    await userEvent.setup().click(await screen.findByText("feat/receipts"))
    await screen.findByRole("grid", { name: "Cost of feat/receipts by model" })

    expect(screen.queryByRole("textbox", { name: "Budget in USD" })).toBeNull()
  })

  it("disables the budget on rows kept from the last workspace", async () => {
    const { switchWorkspace } = await renderSwitching()
    const user = userEvent.setup()
    const menu = () =>
      screen.getByRole("button", { name: /^Actions for feat\/receipts/ })

    await screen.findByText("feat/receipts")
    await user.click(menu())
    expect(
      screen.getByRole("menuitem", { name: /Change budget/ }),
    ).toBeEnabled()
    await user.keyboard("{Escape}")

    switchWorkspace()
    await screen.findByText(
      "Updating. These tasks are from the last selection.",
    )
    await user.click(menu())
    expect(
      screen.getByRole("menuitem", { name: /Change budget/ }),
    ).toHaveAttribute("aria-disabled", "true")
  })

  it("saves an open dialog's budget to the workspace it was opened in", async () => {
    const { switchWorkspace, puts } = await renderSwitching()
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("button", {
        name: /^Actions for feat\/receipts/,
      }),
    )
    await user.click(screen.getByRole("menuitem", { name: /Change budget/ }))
    const field = await screen.findByRole("textbox", { name: "Budget in USD" })

    switchWorkspace()
    await user.clear(field)
    await user.type(field, "8")
    await user.click(screen.getByRole("button", { name: "Save budget" }))

    await waitFor(() => expect(puts).toHaveLength(1))
    expect(puts[0].searchParams.get("workspace_id")).toBe("ws-platform")
  })

  it("closes an open dialog when its organization is left", async () => {
    const { switchOrganization, puts } = await renderSwitching()
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("button", {
        name: /^Actions for feat\/receipts/,
      }),
    )
    await user.click(screen.getByRole("menuitem", { name: /Change budget/ }))
    await screen.findByRole("dialog")

    switchOrganization()
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(puts).toHaveLength(0)
  })

  it("keeps an open dialog and its draft when the list empties under it", async () => {
    const { switchWorkspace, puts } = await renderSwitching("empty")
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("button", {
        name: /^Actions for feat\/receipts/,
      }),
    )
    await user.click(screen.getByRole("menuitem", { name: /Change budget/ }))
    const field = await screen.findByRole("textbox", { name: "Budget in USD" })
    await user.clear(field)
    await user.type(field, "9")

    switchWorkspace()
    await screen.findByText("No receipts in the last 7 days")
    expect(screen.getByRole("textbox", { name: "Budget in USD" })).toHaveValue(
      "9",
    )
    await user.click(screen.getByRole("button", { name: "Save budget" }))
    await waitFor(() => expect(puts).toHaveLength(1))
    expect(puts[0].searchParams.get("workspace_id")).toBe("ws-platform")
  })

  it("saves a budget for the row's branch and reads the list again", async () => {
    const items = [
      receipt({ budget: taskBudget({ source: null, limit_usd: null }) }),
    ]
    const puts: { url: URL; body: unknown }[] = []
    const asked = mockApi({
      items,
      onBudgetPut: (url, body) => {
        puts.push({ url, body })
        items[0] = receipt({ budget: taskBudget({ limit_usd: 8 }) })
      },
    })
    await renderBreakdown()
    const user = userEvent.setup()

    await user.click(
      await screen.findByRole("button", { name: "Actions for feat/receipts" }),
    )
    await user.click(screen.getByRole("menuitem", { name: /Set budget/ }))
    await user.type(
      await screen.findByRole("textbox", { name: "Budget in USD" }),
      "8",
    )
    await user.click(screen.getByRole("button", { name: "Save budget" }))

    expect(await screen.findByText(/\$1\.50 of \$8\.00/)).toBeVisible()
    expect(puts).toHaveLength(1)
    expect(puts[0].body).toEqual({
      repo: "acme/api",
      branch: "feat/receipts",
      limit_usd: 8,
    })
    expect(puts[0].url.searchParams.get("workspace_id")).toBe("ws-platform")
    const reads = asked.filter((url) => url.pathname.endsWith("/receipts"))
    expect(reads.length).toBeGreaterThanOrEqual(2)
  })
})
