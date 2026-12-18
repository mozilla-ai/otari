import { Outlet } from "@tanstack/react-router"
import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { TaskBudget } from "@/client"
import { TaskBudgetDialog } from "@/features/receipts/TaskBudgetDialog"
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
  const onClose = vi.fn()
  await renderWithRouter(
    <TaskBudgetDialog
      task={TASK}
      budget={budget}
      workspaceId={workspaceId}
      onClose={onClose}
    />,
    {
      shell: (
        <Provider>
          <Outlet />
        </Provider>
      ),
    },
  )
  return onClose
}

afterEach(() => {
  vi.restoreAllMocks()
})

const field = () => screen.getByRole("textbox", { name: "Budget in USD" })
const save = () => screen.getByRole("button", { name: "Save budget" })
const remove = () => screen.getByRole("button", { name: "Remove budget" })

describe("TaskBudgetDialog", () => {
  it("starts empty with Save disabled where no budget is set", async () => {
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    expect(screen.getByRole("dialog")).toBeVisible()
    expect(field()).toHaveValue("")
    expect(save()).toBeDisabled()
    expect(screen.queryByRole("button", { name: "Remove budget" })).toBeNull()
    expect(screen.getByText(/once five of your other branches/)).toBeVisible()
  })

  it("starts from the budget the user set, and offers Remove", async () => {
    await renderEditor(taskBudget({ limit_usd: 5 }))
    expect(field()).toHaveValue("5")
    expect(remove()).toBeVisible()
    expect(screen.getByText(/asks before it goes past/)).toBeVisible()
  })

  it("keeps a budget set to the micro-dollar valid as it stands", async () => {
    await renderEditor(taskBudget({ limit_usd: 0.125 }))
    expect(field()).toHaveValue("0.125")
    expect(save()).toBeEnabled()
    expect(screen.queryByText(/Enter an amount above 0/)).toBeNull()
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
    expect(screen.queryByRole("button", { name: "Remove budget" })).toBeNull()
  })

  it.each(["0", "-1", "abc", "1.2345678", "1,5", "$"])(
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
    ["0.125", 0.125],
  ])("saves %j as %d and closes", async (text, amount) => {
    const puts = mockApi()
    const onClose = await renderEditor(
      taskBudget({ source: null, limit_usd: null }),
    )
    const user = userEvent.setup()
    await user.type(field(), text)
    await user.click(save())

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(puts).toHaveLength(1)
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

  it("locks the amount while the save is on its way", async () => {
    let release = () => {}
    const puts = mockApi(
      false,
      new Promise<void>((resolve) => {
        release = resolve
      }),
    )
    await renderEditor(taskBudget({ source: null, limit_usd: null }))
    const user = userEvent.setup()
    await user.type(field(), "4")
    await user.click(save())
    await waitFor(() => expect(puts).toHaveLength(1))
    expect(field()).toBeDisabled()
    release()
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

  it("removes the budget after a confirm by sending a null limit, and closes", async () => {
    const puts = mockApi()
    const onClose = await renderEditor(taskBudget())
    const user = userEvent.setup()
    await user.click(remove())
    expect(puts).toHaveLength(0)
    await user.click(remove())

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(puts).toHaveLength(1)
    expect(puts[0].body).toEqual({ ...TASK, limit_usd: null })
  })

  it("stays open with the error when the removal fails", async () => {
    const puts = mockApi(true)
    const onClose = await renderEditor(taskBudget())
    const user = userEvent.setup()
    await user.click(remove())
    await user.click(remove())

    await waitFor(() => expect(puts).toHaveLength(1))
    expect(await screen.findByText(/boom/)).toBeVisible()
    expect(onClose).not.toHaveBeenCalled()
  })

  it("stays open with the error when the save fails", async () => {
    mockApi(true)
    const onClose = await renderEditor(
      taskBudget({ source: null, limit_usd: null }),
    )
    const user = userEvent.setup()
    await user.type(field(), "3")
    await user.click(save())

    expect(await screen.findByText(/boom/)).toBeVisible()
    expect(onClose).not.toHaveBeenCalled()
  })
})
