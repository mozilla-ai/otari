import { Outlet } from "@tanstack/react-router"
import { screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { RuleActionDialog } from "@/features/rules/RuleActionDialog"
import type { Rule } from "@/features/rules/rules"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap, organizationContext } from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

const PLATFORM = { workspaceId: "ws-platform", team: "Platform", policyId: "q" }
const DATA = { workspaceId: "ws-data", team: "Data", policyId: "p" }

const SHARED = {
  id: "spend-each-d",
  name: "Per person",
  type: "spend",
  people: [],
  teamDefault: {
    ...PLATFORM,
    budgetId: "d",
    max: 25,
    period: { reset_alignment: "calendar_week", budget_duration_sec: null },
    workspaces: [PLATFORM, DATA],
  },
} as unknown as Rule

describe("RuleActionDialog", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("stops the default of the workspace the caller manages, and names it", async () => {
    const deletes: string[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const path = String(input).replace(API_ROOT, "").split("?")[0]
      if (init?.method === "DELETE") {
        deletes.push(path)
        return new Response(null, { status: 204 })
      }
      return Response.json(
        path === "/organizations/me"
          ? organizationContext({
              role: "member",
              deployment_operator: false,
              workspace_memberships: [
                {
                  workspace_id: DATA.workspaceId,
                  workspace_name: DATA.team,
                  role: "admin",
                } as never,
              ],
            })
          : { data: [], count: 0 },
      )
    })
    const onClose = vi.fn()
    await renderWithRouter(
      <RuleActionDialog
        pending={{ action: "stop-default", rule: SHARED }}
        onClose={onClose}
      />,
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

    expect(
      await screen.findByText(
        "Stop giving this limit to people added to Data later?",
      ),
    ).toBeVisible()
    await userEvent
      .setup()
      .click(screen.getByRole("button", { name: "Stop giving this limit" }))

    await waitFor(() => expect(onClose).toHaveBeenCalled())
    expect(deletes).toEqual(["/workspaces/ws-data/member-budget-policies/p"])
  })
})
