import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { KeyScope } from "@/client"
import { EditKeyForm } from "@/features/keys/EditKeyForm"
import { API_ROOT } from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  apiKey,
  bootstrap,
  budget,
  organizationContext,
  organizationSpendCeiling,
  workspace,
  workspaceBudgetDefault,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"
import { selectTrigger } from "@/tests/select"

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

const WORKSPACE_ID = "ws-data"
const KEY_ID = "key-1"

/**
 * An organization admin's view: two budgets, one of them the Data workspace's
 * per-person default, and the key capped by `capBudgetId` if given.
 */
function mockApi({ capBudgetId }: { capBudgetId?: string } = {}) {
  const budgets = [
    budget({ budget_id: "b-default", name: "Each Data member, weekly" }),
    budget({ budget_id: "b-team", name: "Team standard" }),
  ]
  const ceilings = capBudgetId
    ? [
        organizationSpendCeiling({
          scope_type: "api_token",
          scope_id: KEY_ID,
          budget_id: capBudgetId,
          name: "Each Data member, weekly",
        }),
      ]
    : []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url === `${API_ROOT}/organizations/me`) {
      return json(
        organizationContext({ role: "admin", deployment_operator: false }),
      )
    }
    if (url.includes("/organizations/me/budgets")) {
      return json({ data: budgets, count: budgets.length })
    }
    if (url.includes("/organizations/me/spend-ceilings")) {
      return json({ data: ceilings, count: ceilings.length })
    }
    if (url.includes(`/workspaces/${WORKSPACE_ID}/member-budget-policies`)) {
      const rows = [
        workspaceBudgetDefault({
          workspace_id: WORKSPACE_ID,
          budget_id: "b-default",
        }),
      ]
      return json({ data: rows, count: rows.length })
    }
    if (url.startsWith(`${API_ROOT}/workspaces?`)) {
      return json({
        data: [workspace({ id: WORKSPACE_ID, name: "Data" })],
        count: 1,
      })
    }
    return json([])
  })
}

async function openBudgetPicker() {
  const user = userEvent.setup()
  await renderWithRouter(<div />, {
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap()}>
          <SelectedWorkspaceProvider>
            <EditKeyForm
              isOpen
              isDeploymentWide={false}
              apiKey={apiKey({ id: KEY_ID, key_name: "ci-bot" })}
              onClose={() => undefined}
            />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
  const dialog = await screen.findByRole("dialog")
  const label = "Budget (optional)"
  await waitFor(() => expect(selectTrigger(label, dialog)).toBeEnabled())
  await user.click(selectTrigger(label, dialog))
  return dialog
}

describe("EditKeyForm's budget picker", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("does not offer a budget that backs a workspace's per-person default", async () => {
    mockApi()
    await openBudgetPicker()

    expect(
      await screen.findByRole("option", { name: /^Team standard/ }),
    ).toBeVisible()
    expect(
      screen.queryByRole("option", { name: /^Each Data member/ }),
    ).not.toBeInTheDocument()
  })

  it("still names the default a key is already capped by", async () => {
    mockApi({ capBudgetId: "b-default" })
    await openBudgetPicker()

    expect(
      await screen.findAllByRole("option", { name: /Each Data member/ }),
    ).toHaveLength(1)
  })
})

describe("EditKeyForm's scopes", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  /** The form for a key holding `scopes`, on the operator's surface or a member's. */
  async function openForm(scopes: KeyScope[], isDeploymentWide: boolean) {
    const patches: Record<string, unknown>[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input)
      if ((init?.method ?? "GET").toUpperCase() === "PATCH") {
        const body = JSON.parse(String(init?.body ?? "{}")) as Record<
          string,
          unknown
        >
        patches.push(body)
        return json(apiKey({ id: KEY_ID, scopes: body.scopes as KeyScope[] }))
      }
      if (url === `${API_ROOT}/organizations/me`) {
        return json(
          organizationContext({
            role: "admin",
            deployment_operator: isDeploymentWide,
          }),
        )
      }
      const paginated = [
        "/organizations/me/budgets",
        "/organizations/me/spend-ceilings",
        "/member-budget-policies",
        `${API_ROOT}/workspaces?`,
      ].some((path) => url.includes(path))
      return json(paginated ? { data: [], count: 0 } : [])
    })
    const user = userEvent.setup()
    await renderWithRouter(<div />, {
      shell: (
        <Provider>
          <DeploymentProvider value={bootstrap()}>
            <SelectedWorkspaceProvider>
              <EditKeyForm
                isOpen
                isDeploymentWide={isDeploymentWide}
                apiKey={apiKey({ id: KEY_ID, key_name: "scraper", scopes })}
                onClose={() => undefined}
              />
            </SelectedWorkspaceProvider>
          </DeploymentProvider>
        </Provider>
      ),
    })
    const dialog = await screen.findByRole("dialog")
    const save = async () => {
      const submit = within(dialog).getByRole("button", { name: "Save" })
      await waitFor(() => expect(submit).toBeEnabled())
      await user.click(submit)
      await waitFor(() => expect(patches).toHaveLength(1))
      return patches[0]
    }
    return { user, dialog, save }
  }

  const metricsBox = (dialog: HTMLElement) =>
    within(dialog).queryByRole("checkbox", {
      name: /Scrape Prometheus metrics/,
    })

  it("lets the operator grant the metrics scope", async () => {
    const { user, dialog, save } = await openForm(["inference:run"], true)
    await user.click(
      within(dialog).getByRole("button", { name: /Advanced scopes/ }),
    )
    const box = metricsBox(dialog)
    if (!box) throw new Error("no metrics scope on the operator's form")
    await user.click(box)

    expect((await save()).scopes).toEqual(["inference:run", "metrics:read"])
  })

  it("keeps the metrics scope an operator granted when a member saves", async () => {
    const { dialog, save } = await openForm(
      ["inference:run", "metrics:read"],
      false,
    )
    expect(metricsBox(dialog)).toBeChecked()

    expect((await save()).scopes).toEqual(["inference:run", "metrics:read"])
  })

  it("lets a member drop the metrics scope", async () => {
    const { user, dialog, save } = await openForm(
      ["inference:run", "metrics:read"],
      false,
    )
    const box = metricsBox(dialog)
    if (!box) throw new Error("no metrics scope on the member's form")
    await user.click(box)

    expect((await save()).scopes).toEqual(["inference:run"])
  })
})

describe("EditKeyForm's owner note", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it.each([
    { read: "is still out", answer: () => new Promise<Response>(() => {}) },
    { read: "failed", answer: async () => json({ detail: "no" }, 500) },
  ])(
    "does not call the owner new while the users read $read",
    async ({ answer: users }) => {
      mockApi()
      const answer = vi.mocked(fetch).getMockImplementation()
      vi.mocked(fetch).mockImplementation(async (input, init) =>
        String(input).includes(`${API_ROOT}/users`)
          ? users()
          : answer!(input, init),
      )
      await renderWithRouter(<div />, {
        shell: (
          <Provider>
            <DeploymentProvider value={bootstrap()}>
              <SelectedWorkspaceProvider>
                <EditKeyForm
                  isOpen
                  isDeploymentWide
                  apiKey={apiKey({ id: KEY_ID, user_id: "owner-1" })}
                  onClose={() => undefined}
                />
              </SelectedWorkspaceProvider>
            </DeploymentProvider>
          </Provider>
        ),
      })
      const dialog = await screen.findByRole("dialog")
      await waitFor(() =>
        expect(
          vi
            .mocked(fetch)
            .mock.calls.some(([url]) =>
              String(url).includes(`${API_ROOT}/users`),
            ),
        ).toBe(true),
      )

      expect(
        within(dialog).queryByText(/starts unrestricted/),
      ).not.toBeInTheDocument()
    },
  )
})
