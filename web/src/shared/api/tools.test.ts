// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, renderHook, waitFor } from "@testing-library/react"
import { createElement, type ReactNode } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"

import {
  useMcpCatalogPopular,
  useMcpCatalogServers,
} from "@/shared/api/mcpCatalog"
import { workspaceMcpScope } from "@/shared/api/mcpServerScope"
import { useDeleteOrganizationMcpServer } from "@/shared/api/organizationMcpServers"
import { useSwitchOrganization } from "@/shared/api/organizations"
import { usePlaygroundTools } from "@/shared/api/playground"
import { ORGANIZATION_CONTEXT } from "@/shared/api/queryKeys"
import {
  useCheckMcpServer,
  useDisconnectMcp,
  useMcpServerConnections,
  useMcpServerProbes,
  useMyMcpConnections,
  useMyMcpServerTools,
  useRemoveMcpServerConnection,
  useSetSandboxCredential,
  useSetWorkspaceWebSearchConfig,
  useTools,
  useWorkspaceMcpServers,
  useWorkspaceWebSearchConfig,
} from "@/shared/api/tools"
import {
  usePinWorkspaceWebSearchKey,
  useSetOrgWebSearchKeyDefault,
} from "@/shared/api/webSearchKeys"
import { organizationContext } from "@/tests/fixtures"

afterEach(() => {
  vi.restoreAllMocks()
})

function setup() {
  const toolReads: string[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input)
    if (url.endsWith("/my-tools")) toolReads.push(url)
    return Response.json({})
  })
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client }, children)
  return { wrapper, toolReads }
}

describe("a member's own tools on a server", () => {
  it("are read again after a check of the server", async () => {
    const { wrapper, toolReads } = setup()
    const { result } = renderHook(
      () => ({
        tools: useMyMcpServerTools("w-1", "s-1", true),
        check: useCheckMcpServer(),
      }),
      { wrapper },
    )
    await waitFor(() => expect(result.current.tools.isSuccess).toBe(true))
    expect(toolReads).toHaveLength(1)

    await act(() =>
      result.current.check.mutateAsync({
        scope: workspaceMcpScope("w-1"),
        serverId: "s-1",
      }),
    )

    await waitFor(() => expect(toolReads).toHaveLength(2))
  })

  it("are read again after the member disconnects", async () => {
    const { wrapper, toolReads } = setup()
    const { result } = renderHook(
      () => ({
        tools: useMyMcpServerTools("w-1", "s-1", true),
        disconnect: useDisconnectMcp(),
      }),
      { wrapper },
    )
    await waitFor(() => expect(result.current.tools.isSuccess).toBe(true))

    await act(() =>
      result.current.disconnect.mutateAsync({
        workspaceId: "w-1",
        serverId: "s-1",
      }),
    )

    await waitFor(() => expect(toolReads).toHaveLength(2))
  })
})

describe("the workspace's server list", () => {
  function listReads() {
    const reads: string[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input)
      if ((init?.method ?? "GET") === "DELETE") {
        return new Response(null, { status: 204 })
      }
      if (url.includes("/mcp-servers?")) reads.push(url)
      return Response.json({ data: [], count: 0 })
    })
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(QueryClientProvider, { client }, children)
    return { wrapper, reads }
  }

  // Its Connections column counts connected users, so either disconnect moves it.
  it("is read again after the caller disconnects", async () => {
    const { wrapper, reads } = listReads()
    const { result } = renderHook(
      () => ({
        servers: useWorkspaceMcpServers("w-1"),
        disconnect: useDisconnectMcp(),
      }),
      { wrapper },
    )
    await waitFor(() => expect(result.current.servers.isSuccess).toBe(true))

    await act(() =>
      result.current.disconnect.mutateAsync({
        workspaceId: "w-1",
        serverId: "s-1",
      }),
    )

    await waitFor(() => expect(reads).toHaveLength(2))
  })

  it("is read again after a manager removes someone's connection", async () => {
    const { wrapper, reads } = listReads()
    const { result } = renderHook(
      () => ({
        servers: useWorkspaceMcpServers("w-1"),
        remove: useRemoveMcpServerConnection(),
      }),
      { wrapper },
    )
    await waitFor(() => expect(result.current.servers.isSuccess).toBe(true))

    await act(() =>
      result.current.remove.mutateAsync({
        scope: workspaceMcpScope("w-1"),
        serverId: "s-1",
        userId: "alice",
      }),
    )

    await waitFor(() => expect(reads).toHaveLength(2))
  })
})

describe("a server's connected users", () => {
  it("keep the last page on screen while the next loads, but never another server's", async () => {
    const pending: Array<() => void> = []
    vi.spyOn(globalThis, "fetch").mockImplementation(
      (input) =>
        new Promise((resolve) => {
          const reply = () =>
            resolve(
              Response.json({
                data: [{ user_id: String(input) }],
                count: 60,
              }),
            )
          pending.push(reply)
        }),
    )
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(QueryClientProvider, { client }, children)
    const { result, rerender } = renderHook(
      ({ serverId, page }: { serverId: string; page: number }) =>
        useMcpServerConnections(
          workspaceMcpScope("w-1"),
          serverId,
          { page, pageSize: 25 },
          true,
        ),
      { wrapper, initialProps: { serverId: "s-1", page: 0 } },
    )
    await waitFor(() => expect(pending).toHaveLength(1))
    act(() => pending[0]())
    await waitFor(() => expect(result.current.isSuccess).toBe(true))

    rerender({ serverId: "s-1", page: 1 })
    expect(result.current.data?.data).toHaveLength(1)
    expect(result.current.isPlaceholderData).toBe(true)

    rerender({ serverId: "s-2", page: 1 })
    expect(result.current.data).toBeUndefined()
  })
})

describe("the MCP page's workspace reads", () => {
  const LEFT = "11111111-1111-1111-1111-111111111111"

  it("are not read again for the workspace an organization switch leaves", async () => {
    const reads: string[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith("/organizations/me/switch")) {
        return Response.json(organizationContext())
      }
      reads.push(url)
      return Response.json({ data: [], count: 0 })
    })
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    client.setQueryData(
      ORGANIZATION_CONTEXT,
      organizationContext({
        workspace_memberships: [
          { workspace_id: LEFT, name: "Left", role: "owner" },
        ],
      }),
    )
    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(QueryClientProvider, { client }, children)
    const { result } = renderHook(
      () => {
        useMyMcpConnections(LEFT)
        useMyMcpServerTools(LEFT, "s-1", true)
        useMcpServerConnections(
          workspaceMcpScope(LEFT),
          "s-1",
          { page: 0, pageSize: 25 },
          true,
        )
        useMcpServerProbes(LEFT, ["https://mcp.example.com/mcp"])
        useMcpCatalogServers({
          query: "x",
          page: 0,
          pageSize: 25,
          workspaceId: LEFT,
        })
        useMcpCatalogPopular(LEFT)
        return useSwitchOrganization()
      },
      { wrapper },
    )
    await waitFor(() => expect(reads).toHaveLength(6))

    await act(() => result.current.mutateAsync("org-there"))

    // Given the other reads a chance to go out, none of them names the workspace left.
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(reads).toHaveLength(6)
  })
})

/** Counts the reads of each path, whatever they answer. */
function countReads() {
  const { wrapper } = setup()
  const reads = (path: string) =>
    vi
      .mocked(globalThis.fetch)
      .mock.calls.filter(
        ([input, init]) =>
          (init?.method ?? "GET") === "GET" &&
          new URL(String(input), "http://localhost").pathname.endsWith(path),
      ).length
  return { wrapper, reads }
}

it("reads the tool list again after a sandbox key is saved", async () => {
  const { wrapper, reads } = countReads()
  const { result } = renderHook(
    () => ({ tools: useTools(), save: useSetSandboxCredential() }),
    { wrapper },
  )
  await waitFor(() => expect(result.current.tools.isSuccess).toBe(true))
  expect(reads("/tools")).toBe(1)

  await act(() => result.current.save.mutateAsync({ api_key: "e2b" }))
  await waitFor(() => expect(reads("/tools")).toBe(2))
})

it.each([
  ["a sandbox key is saved", useSetSandboxCredential, { api_key: "e2b" }],
  [
    "an organization key is made the default",
    useSetOrgWebSearchKeyDefault,
    "k",
  ],
  [
    "a workspace pins a key",
    usePinWorkspaceWebSearchKey,
    { workspaceId: "w-1", keyIds: ["k"] },
  ],
])(
  "reads what a workspace may use again after %s",
  async (_what, use, body) => {
    const { wrapper, reads } = countReads()
    const { result } = renderHook(
      () => ({ may: usePlaygroundTools("w-1"), write: use() }),
      { wrapper },
    )
    await waitFor(() => expect(result.current.may.isSuccess).toBe(true))
    const read = () => reads("/playground/tools")
    expect(read()).toBe(1)

    await act(async () => {
      await result.current.write.mutateAsync(body as never)
    })
    await waitFor(() => expect(read()).toBe(2))
  },
)

it("reads the catalog again after an organization server is deleted", async () => {
  const { wrapper, reads } = countReads()
  const { result } = renderHook(
    () => ({
      popular: useMcpCatalogPopular("w-1"),
      remove: useDeleteOrganizationMcpServer(),
    }),
    { wrapper },
  )
  await waitFor(() => expect(result.current.popular.isSuccess).toBe(true))
  const before = reads("/popular")
  expect(before).toBeGreaterThan(0)

  await act(() => result.current.remove.mutateAsync("s-1"))
  await waitFor(() => expect(reads("/popular")).toBe(before + 1))
})

it("keeps a saved web search row over an older read that answers late", async () => {
  const { wrapper } = setup()
  let answerRead = () => {}
  const late = new Promise<void>((resolve) => {
    answerRead = resolve
  })
  let reads = 0
  vi.mocked(globalThis.fetch).mockImplementation(async (_input, init) => {
    if (init?.method === "PUT") return Response.json({ max_results: 9 })
    reads += 1
    if (reads > 1) await late
    return Response.json({ max_results: 1 })
  })
  const { result } = renderHook(
    () => ({
      row: useWorkspaceWebSearchConfig("w-1"),
      save: useSetWorkspaceWebSearchConfig(),
    }),
    { wrapper },
  )
  await waitFor(() => expect(result.current.row.isSuccess).toBe(true))
  act(() => void result.current.row.refetch())
  await waitFor(() => expect(reads).toBe(2))

  await act(() =>
    result.current.save.mutateAsync({
      workspaceId: "w-1",
      body: { enabled: true, max_results: 9 },
    }),
  )
  await act(async () => {
    answerRead()
    // Long enough for the late answer to be stored, were it still wanted.
    await new Promise((resolve) => setTimeout(resolve, 50))
  })

  await waitFor(() => expect(result.current.row.data?.max_results).toBe(9))
})
