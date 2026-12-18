import { Outlet } from "@tanstack/react-router"
import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { TaskBudget } from "@/client"
import { TaskBudgetEditor } from "@/features/receipts/TaskBudgetEditor"
import { API_ROOT } from "@/shared/api/client"
import { taskBudget } from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

const TASK = { repo: "acme/api", branch: "feat/receipts" }

interface Put {
  url: URL
  body: unknown
}

function mockApi(refuse = false, hold?: Promise<void>) {
  const puts: Put[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = new URL(String(input), "http://test")
    const path = String(input).slice(API_ROOT.length).split("?")[0]
    if (path === "/organizations/me/receipts/budget") {
      puts.push({
        url,
        body: JSON.parse(String(init?.body)),
      })
      await hold
      if (refuse) return Response.json({ detail: "boom" }, { status: 403 })
      return Response.json({})
    }
    return Response.json({ detail: `unmocked ${path}` }, { status: 500 })
  })
  return puts
}

async function renderEditor(budget: TaskBudget, workspaceId?: string) {
  await renderWithRouter(
    <TaskBudgetEditor task={TASK} budget={budget} workspaceId={workspaceId} />,
    {
      shell: (
        <Provider>
          <Outlet />
        </Provider>
      ),
    },
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

const field = () => screen.getByRole("textbox", { name: "Budget in USD" })
const save = () => screen.getByRole("button", { name: "Save" })

describe("TaskBudgetEditor", () => {
  it("starts empty with Save disabled where no budget is set", async () => {
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    expect(field()).toHaveValue("")
    expect(save()).toBeDisabled()
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull()
    expect(screen.getByText(/once five of your other branches/)).toBeVisible()
  })

  it("starts from the budget the user set, and offers Remove", async () => {
    await renderEditor(taskBudget({ limit_usd: 5 }))
    expect(field()).toHaveValue("5")
    expect(screen.getByRole("button", { name: "Remove" })).toBeVisible()
    expect(screen.getByText(/You set this budget\./)).toBeVisible()
  })

  it("mentions the suggestion beside a budget the user set", async () => {
    await renderEditor(taskBudget({ suggested_usd: 3 }))
    expect(screen.getByText(/suggest \$3\.00/)).toBeVisible()
  })

  it("explains a budget read from history, with no Remove", async () => {
    await renderEditor(
      taskBudget({
        source: "history",
        limit_usd: 4,
        suggested_usd: 4,
        history_tasks: 8,
      }),
    )
    expect(field()).toHaveValue("")
    expect(screen.getByText(/so \$4\.00 is used/)).toBeVisible()
    expect(screen.getByText(/your 8 other branches/)).toBeVisible()
    expect(screen.queryByRole("button", { name: "Remove" })).toBeNull()
  })

  it.each(["0", "-1", "abc", "1.234", "1,5", "$"])(
    "keeps Save disabled for %j",
    async (text) => {
      await renderEditor(taskBudget({ source: null, limit_usd: null }))
      await userEvent.setup().type(field(), text)
      expect(save()).toBeDisabled()
    },
  )

  it("keeps Save disabled for an amount too large to be a number", async () => {
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    await userEvent.setup().click(field())
    await userEvent.setup().paste("9".repeat(309))
    expect(save()).toBeDisabled()
  })

  it("says what to enter when the amount is invalid", async () => {
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    await userEvent.setup().type(field(), "abc")
    expect(await screen.findByText(/Enter an amount above 0/)).toBeVisible()
  })

  it.each([
    ["3", 3],
    ["2.50", 2.5],
    ["$7.5", 7.5],
  ])("saves %j as %d", async (text, amount) => {
    const puts = mockApi()
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    const user = userEvent.setup()
    await user.type(field(), text)
    await user.click(save())

    await waitFor(() => expect(puts).toHaveLength(1))
    expect(puts[0].body).toEqual({ ...TASK, limit_usd: amount })
    expect(puts[0].url.searchParams.has("workspace_id")).toBe(false)
  })

  it("saves on Enter", async () => {
    const puts = mockApi()
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    await userEvent.setup().type(field(), "4{Enter}")
    await waitFor(() => expect(puts).toHaveLength(1))
    expect(puts[0].body).toEqual({ ...TASK, limit_usd: 4 })
  })

  it("sends one request when Enter is pressed during a pending save", async () => {
    let release = () => {}
    const puts = mockApi(
      false,
      new Promise<void>((resolve) => {
        release = resolve
      }),
    )
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    const user = userEvent.setup()
    await user.type(field(), "4{Enter}")
    await waitFor(() => expect(puts).toHaveLength(1))
    await user.type(field(), "{Enter}")
    release()
    expect(puts).toHaveLength(1)
  })

  it("sends the workspace it was given", async () => {
    const puts = mockApi()
    await renderEditor(taskBudget(), "ws-platform")
    const user = userEvent.setup()
    await user.clear(field())
    await user.type(field(), "6")
    await user.click(save())

    await waitFor(() => expect(puts).toHaveLength(1))
    expect(puts[0].url.searchParams.get("workspace_id")).toBe("ws-platform")
    expect(puts[0].body).toEqual({ ...TASK, limit_usd: 6 })
  })

  it("removes the budget by sending a null limit, and clears the field", async () => {
    const puts = mockApi()
    await renderEditor(taskBudget())
    const user = userEvent.setup()
    await user.click(screen.getByRole("button", { name: "Remove" }))

    await waitFor(() => expect(puts).toHaveLength(1))
    expect(puts[0].body).toEqual({ ...TASK, limit_usd: null })
    expect(field()).toHaveValue("")
  })

  it("keeps an amount typed while the removal is pending", async () => {
    let release = () => {}
    const puts = mockApi(
      false,
      new Promise<void>((resolve) => {
        release = resolve
      }),
    )
    await renderEditor(taskBudget())
    const user = userEvent.setup()
    await user.click(screen.getByRole("button", { name: "Remove" }))
    await waitFor(() => expect(puts).toHaveLength(1))
    await user.clear(field())
    await user.type(field(), "7")
    release()

    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Remove" })).toBeEnabled(),
    )
    expect(field()).toHaveValue("7")
  })

  it("keeps the amount in the field when the removal fails", async () => {
    const puts = mockApi(true)
    await renderEditor(taskBudget())
    const amount = (field() as HTMLInputElement).value
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Remove" }))

    await waitFor(() => expect(puts).toHaveLength(1))
    expect(await screen.findByText(/boom/)).toBeVisible()
    expect(amount).not.toBe("")
    expect(field()).toHaveValue(amount)
  })

  it("shows the error when the save fails", async () => {
    mockApi(true)
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    const user = userEvent.setup()
    await user.type(field(), "3")
    await user.click(save())

    expect(await screen.findByText(/boom/)).toBeVisible()
  })
})
