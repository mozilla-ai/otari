import { Outlet } from "@tanstack/react-router"
import { screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ChangeDefaultDialog } from "@/features/rules/ChangeDefaultDialog"
import type { TeamDefault } from "@/features/rules/rules"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap } from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

const WEEKLY: TeamDefault = {
  workspaceId: "ws-data",
  team: "Data",
  policyId: "p",
  budgetId: "d",
  max: 25,
  period: { reset_alignment: "calendar_week", budget_duration_sec: null },
  workspaces: [{ workspaceId: "ws-data", team: "Data", policyId: "p" }],
}

async function renderDialog(
  teamDefault: TeamDefault,
  routes: Record<string, unknown> = {},
) {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const path = String(input).replace(API_ROOT, "").split("?")[0]
    return Response.json(routes[path] ?? { data: [], count: 0 })
  })
  await renderWithRouter(
    <ChangeDefaultDialog teamDefault={teamDefault} onClose={() => {}} />,
    {
      url: "/guardrails",
      shell: (
        <Provider>
          <DeploymentProvider value={bootstrap()}>
            <Outlet />
          </DeploymentProvider>
        </Provider>
      ),
    },
  )
}

describe("Change a workspace's default limit", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("says the period the workspace's limit already runs on", async () => {
    await renderDialog(WEEKLY)
    const field = await screen.findByRole("textbox", {
      name: "Spend limit, in dollars",
    })
    expect(field).toHaveValue("25")
    expect(
      screen.getByText(
        "A request that would take a person past the limit is refused until their week resets, and the refusal shows in Traces.",
      ),
    ).toBeVisible()
  })

  it("says it is for each person added to the workspace", async () => {
    await renderDialog(WEEKLY)
    expect(
      await screen.findByRole("dialog", {
        name: `Default limit for each person added to ${WEEKLY.team}`,
      }),
    ).toHaveTextContent(
      "Each person gets the full amount, people added later included.",
    )
  })

  it("opens a $0 limit on $0, not empty", async () => {
    await renderDialog({ ...WEEKLY, max: 0 })
    expect(
      await screen.findByRole("textbox", { name: "Spend limit, in dollars" }),
    ).toHaveValue("0")
  })

  it("calls a monthly limit monthly", async () => {
    await renderDialog({
      ...WEEKLY,
      period: { reset_alignment: "calendar_month", budget_duration_sec: null },
    })
    expect(
      await screen.findByRole("textbox", {
        name: "Monthly spend limit, in dollars",
      }),
    ).toBeVisible()
  })

  it("names the workspace whose own total the budget also is", async () => {
    await renderDialog(WEEKLY, {
      "/organizations/me/spend-ceilings": {
        data: [
          {
            budget_id: WEEKLY.budgetId,
            scope_type: "workspace",
            scope_id: "ws-data",
            provider_key_id: null,
          },
        ],
        count: 1,
      },
    })

    expect(
      await screen.findByText(
        "This budget is also Data’s limit for the whole workspace. Saving changes that limit too.",
      ),
    ).toBeVisible()
  })

  it("says what else a shared budget changes before saving", async () => {
    await renderDialog(WEEKLY, {
      "/workspaces": {
        data: [
          { id: "ws-data", name: "Data" },
          { id: "ws-platform", name: "Platform" },
        ],
        count: 2,
      },
      "/workspaces/ws-platform/member-budget-policies": {
        data: [
          {
            id: "p-platform",
            workspace_id: "ws-platform",
            budget_id: WEEKLY.budgetId,
            provider_key_id: null,
            name: null,
            max_budget: 25,
            budget_duration_sec: null,
            reset_alignment: "calendar_week",
            token_limit: null,
            request_limit: null,
            created_at: "2026-11-01T00:00:00Z",
            updated_at: "2026-11-01T00:00:00Z",
          },
        ],
        count: 1,
      },
    })

    expect(
      await screen.findByText(
        "This budget is also the limit in Platform. Saving changes that limit too.",
      ),
    ).toBeVisible()
    expect(
      screen.getByRole("button", { name: "Update shared budget" }),
    ).toBeEnabled()
  })
})
