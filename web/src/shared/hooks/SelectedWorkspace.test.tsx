import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import {
  SelectedWorkspaceProvider,
  useSelectedWorkspace,
} from "@/shared/hooks/SelectedWorkspace"
import { organizationContext } from "@/tests/fixtures"

const ALPHA = "11111111-1111-1111-1111-111111111111"
const BETA = "22222222-2222-2222-2222-222222222222"

function mockContext(
  workspaces: {
    workspace_id: string
    name: string
    role: string
    inherited?: boolean
  }[],
) {
  vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
    Response.json(
      organizationContext({
        workspaces: workspaces.map((one) => ({ inherited: false, ...one })),
      }),
    ),
  )
}

function Probe() {
  const { selected, workspaces, memberships, select, isSettled } =
    useSelectedWorkspace()
  return (
    <div>
      <span data-testid="selected">{selected?.name ?? "none"}</span>
      <span data-testid="role">
        {selected
          ? `${selected.role}${selected.inherited ? ", inherited" : ""}`
          : "-"}
      </span>
      <span data-testid="settled">{isSettled ? "settled" : "pending"}</span>
      <span data-testid="memberships">
        {memberships.map((one) => `${one.name}:${one.role}`).join()}
      </span>
      <span data-testid="count">{workspaces.length}</span>
      <button type="button" onClick={() => select(BETA)}>
        pick a new one
      </button>
      {workspaces.map((m) => (
        <button
          key={m.workspace_id}
          type="button"
          onClick={() => select(m.workspace_id)}
        >
          pick {m.name}
        </button>
      ))}
    </div>
  )
}

function renderProbe(
  client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  }),
) {
  return render(
    <QueryClientProvider client={client}>
      <SelectedWorkspaceProvider>
        <Probe />
      </SelectedWorkspaceProvider>
    </QueryClientProvider>,
  )
}

describe("SelectedWorkspace", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("selects the first workspace when nothing is remembered", async () => {
    mockContext([
      { workspace_id: ALPHA, name: "Alpha", role: "member" },
      { workspace_id: BETA, name: "Beta", role: "admin" },
    ])
    renderProbe()

    expect(await screen.findByText("Alpha")).toBeInTheDocument()
  })

  it("remembers the chosen workspace across a remount", async () => {
    mockContext([
      { workspace_id: ALPHA, name: "Alpha", role: "member" },
      { workspace_id: BETA, name: "Beta", role: "admin" },
    ])
    const first = renderProbe()
    await userEvent.click(
      await screen.findByRole("button", { name: "pick Beta" }),
    )
    expect(screen.getByTestId("selected")).toHaveTextContent("Beta")

    first.unmount()
    renderProbe()
    expect(await screen.findByText("Beta")).toBeInTheDocument()
  })

  it("falls back to the first workspace when the remembered one is gone", async () => {
    // Removed from that workspace, or a rebuilt deployment minted new ids.
    // Keeping the stored id would leave the switcher pointing at nothing.
    window.localStorage.setItem("otari.dashboard.selectedWorkspace", "vanished")
    mockContext([{ workspace_id: ALPHA, name: "Alpha", role: "member" }])
    renderProbe()

    expect(await screen.findByText("Alpha")).toBeInTheDocument()
    expect(
      window.localStorage.getItem("otari.dashboard.selectedWorkspace"),
    ).toBe(ALPHA)
  })

  it("opens a workspace an organization owner was not added to, with the role they inherit", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      Response.json(
        organizationContext({
          role: "owner",
          workspace_memberships: [],
          workspaces: [
            {
              workspace_id: ALPHA,
              name: "Alpha",
              role: "admin",
              inherited: true,
            },
          ],
        }),
      ),
    )
    renderProbe()

    expect(await screen.findByText("Alpha")).toBeInTheDocument()
    expect(screen.getByTestId("count")).toHaveTextContent("1")
    expect(screen.getByTestId("role")).toHaveTextContent(/^admin, inherited$/)
  })

  it("selects from the memberships of a context that has no list of workspaces", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      Response.json(
        organizationContext({
          workspace_memberships: [
            { workspace_id: ALPHA, name: "Alpha", role: "member" },
          ],
          workspaces: undefined,
        }),
      ),
    )
    renderProbe()

    expect(await screen.findByText("Alpha")).toBeInTheDocument()
    expect(screen.getByTestId("count")).toHaveTextContent("1")
    expect(screen.getByTestId("role")).toHaveTextContent(/^member$/)
  })

  it("reads a list of workspaces sent empty as an answer, not as an older server", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      Response.json(
        organizationContext({
          workspace_memberships: [
            { workspace_id: ALPHA, name: "Alpha", role: "member" },
          ],
          workspaces: [],
        }),
      ),
    )
    renderProbe()

    expect(await screen.findByText("settled")).toBeInTheDocument()
    expect(await screen.findByText("Alpha:member")).toBeInTheDocument()
    expect(screen.getByTestId("count")).toHaveTextContent("0")
    expect(screen.getByTestId("selected")).toHaveTextContent("none")
  })

  it("leaves an inherited workspace out of the memberships", async () => {
    const alpha = { workspace_id: ALPHA, name: "Alpha", role: "member" }
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      Response.json(
        organizationContext({
          workspace_memberships: [alpha],
          workspaces: [
            { ...alpha, inherited: false },
            {
              workspace_id: BETA,
              name: "Beta",
              role: "admin",
              inherited: true,
            },
          ],
        }),
      ),
    )
    renderProbe()

    expect(await screen.findByText("pick Beta")).toBeInTheDocument()
    expect(screen.getByTestId("memberships")).toHaveTextContent(
      /^Alpha:member$/,
    )
  })

  it("stays on the workspace shown when a refresh lists another one first", async () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const beta = { workspace_id: BETA, name: "Beta", role: "admin" }
    mockContext([beta])
    renderProbe(client)
    expect(await screen.findByText("Beta")).toBeInTheDocument()

    mockContext([{ workspace_id: ALPHA, name: "Alpha", role: "admin" }, beta])
    await act(() => client.invalidateQueries())

    expect(await screen.findByText("pick Alpha")).toBeInTheDocument()
    expect(screen.getByTestId("selected")).toHaveTextContent("Beta")
  })

  it("moves to a workspace picked before the list names it", async () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const alpha = { workspace_id: ALPHA, name: "Alpha", role: "member" }
    mockContext([alpha])
    renderProbe(client)
    await userEvent.click(
      await screen.findByRole("button", { name: "pick a new one" }),
    )
    expect(screen.getByTestId("selected")).toHaveTextContent("Alpha")

    mockContext([alpha, { workspace_id: BETA, name: "Beta", role: "owner" }])
    await act(() => client.invalidateQueries())

    expect(await screen.findByText("Beta")).toBeInTheDocument()
    expect(screen.getByTestId("selected")).toHaveTextContent("Beta")
  })

  it("reports no selection when the caller can open no workspace", async () => {
    mockContext([])
    renderProbe()

    expect(await screen.findByTestId("count")).toHaveTextContent("0")
    expect(screen.getByTestId("selected")).toHaveTextContent("none")
  })

  it("settles in the same render that selects the workspace", async () => {
    let answer: (response: Response) => void = () => undefined
    vi.spyOn(globalThis, "fetch").mockImplementation(
      () =>
        new Promise<Response>((resolve) => {
          answer = resolve
        }),
    )
    renderProbe()
    expect(screen.getByTestId("settled")).toHaveTextContent("pending")

    answer(
      Response.json(
        organizationContext({
          workspaces: [
            {
              workspace_id: ALPHA,
              name: "Alpha",
              role: "member",
              inherited: false,
            },
          ],
        }),
      ),
    )

    expect(await screen.findByText("settled")).toBeInTheDocument()
    expect(screen.getByTestId("selected")).toHaveTextContent("Alpha")
  })

  it("settles when the context read fails, with no workspace selected", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      Response.json({ detail: "down" }, { status: 503 }),
    )
    renderProbe()

    expect(await screen.findByText("settled")).toBeInTheDocument()
    expect(screen.getByTestId("selected")).toHaveTextContent("none")
  })
})
