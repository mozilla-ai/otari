import { Outlet } from "@tanstack/react-router"
import { act, screen, waitFor } from "@testing-library/react"
import { useSyncExternalStore } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { CallerWorkspaceMembership } from "@/client"
import { useModeration } from "@/features/rules/useModeration"
import { API_ROOT } from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationGuardrail,
  workspace,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

// The workspace switcher as a store the test moves by hand, so it can trail the
// organization context the page reads, as it can in a browser on a cold load.
const switcher = vi.hoisted(() => {
  let value = {
    memberships: [] as readonly CallerWorkspaceMembership[],
    selected: null as CallerWorkspaceMembership | null,
    select: () => {},
    selections: 0,
    isLoading: true,
    isSettled: false,
    isUnknown: false,
  }
  const listeners = new Set<() => void>()
  return {
    get: () => value,
    set: (next: Partial<typeof value>) => {
      value = { ...value, ...next }
      for (const listener of listeners) listener()
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
  }
})

vi.mock("@/shared/hooks/SelectedWorkspace", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useSelectedWorkspace: () =>
    useSyncExternalStore(switcher.subscribe, switcher.get),
}))

const PLATFORM = workspace({ id: "ws-platform", name: "Platform" })

function Probe() {
  const moderation = useModeration(true)
  return (
    <p data-testid="state">
      {moderation.isLoading ? "loading" : `ready:${moderation.rows.length}`}
    </p>
  )
}

async function renderProbe() {
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const path = String(input).slice(API_ROOT.length).split("?")[0] ?? ""
    const paged = (rows: unknown[] = []) =>
      Response.json({ data: rows, count: rows.length })
    switch (path) {
      case "/organizations/me":
        return Response.json(organizationContext({ role: "owner" }))
      case "/workspaces":
        return paged([PLATFORM])
      case "/organizations/me/guardrails":
        return paged([
          organizationGuardrail({
            id: "g-pii",
            profile: "pii",
            applies_to_all_workspaces: true,
          }),
        ])
      default:
        return paged([])
    }
  })
  await renderWithRouter(<Probe />, {
    url: "/guardrails",
    shell: (
      <Provider>
        <DeploymentProvider value={bootstrap()}>
          <Outlet />
        </DeploymentProvider>
      </Provider>
    ),
  })
}

afterEach(() => {
  vi.restoreAllMocks()
  switcher.set({
    memberships: [],
    selected: null,
    isLoading: true,
    isSettled: false,
  })
})

describe("useModeration while the workspace is chosen", () => {
  it("waits for the selection to settle, then lists what runs in the workspace", async () => {
    await renderProbe()
    // Every read has answered; the switcher has not picked a workspace yet.
    await act(() => new Promise((resolve) => setTimeout(resolve, 100)))
    expect(screen.getByTestId("state")).toHaveTextContent("loading")

    const membership = {
      workspace_id: PLATFORM.id,
      name: "Platform",
      role: "member",
    } as CallerWorkspaceMembership
    act(() =>
      switcher.set({
        memberships: [membership],
        selected: membership,
        isLoading: false,
        isSettled: true,
      }),
    )
    await waitFor(() =>
      expect(screen.getByTestId("state")).toHaveTextContent("ready:1"),
    )
  })

  it("does not wait on an organization with no workspace to select", async () => {
    await renderProbe()
    act(() => switcher.set({ isLoading: false, isSettled: true }))
    await waitFor(() =>
      expect(screen.getByTestId("state")).toHaveTextContent("ready:0"),
    )
  })
})
