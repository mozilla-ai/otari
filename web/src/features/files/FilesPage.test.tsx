import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type { WorkspaceFileEntry } from "@/client"
import { FilesPage } from "@/features/files/FilesPage"
import * as apiClient from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { organizationContext } from "@/tests/fixtures"
import { renderWithRouter } from "@/tests/router"

const WORKSPACE = "77777777-7777-7777-7777-777777777777"
const TREE = `workspace_id=${WORKSPACE}`

function entry(path: string): WorkspaceFileEntry {
  return {
    id: path,
    path,
    bytes: 12,
    mime_type: "text/markdown",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-02T00:00:00Z",
  }
}

const FILES = [
  entry("AGENTS.md"),
  entry("skills/review/SKILL.md"),
  entry("skills/review/notes.md"),
]

interface Call {
  path: string
  method: string
}

function mockApi({
  files = FILES,
  inWorkspace = true,
  pages,
}: {
  files?: WorkspaceFileEntry[]
  inWorkspace?: boolean
  /** Tree pages keyed by the cursor that asks for them ("" for the first). */
  pages?: Record<
    string,
    { data: WorkspaceFileEntry[]; next?: string; has_more?: boolean }
  >
} = {}): Call[] {
  const calls: Call[] = []
  vi.spyOn(apiClient, "apiFetch").mockImplementation(async (path, init) => {
    const method = (init?.method ?? "GET").toUpperCase()
    calls.push({ path, method })
    if (path === "/organizations/me") {
      return organizationContext({
        workspace_memberships: inWorkspace
          ? [{ workspace_id: WORKSPACE, name: "Platform", role: "owner" }]
          : [],
      }) as never
    }
    if (path.startsWith(`/workspace-files?${TREE}&limit=`)) {
      const cursor =
        new URL(path, "http://test").searchParams.get("cursor") ?? ""
      const page = pages?.[cursor] ?? { data: files }
      return {
        data: page.data,
        writable: true,
        has_more: page.has_more ?? page.next !== undefined,
        next_cursor: page.next ?? null,
      } as never
    }
    if (path.startsWith("/workspace-files/content") && method === "GET") {
      const file = new URL(path, "http://test").searchParams.get("path")
      return {
        path: file,
        bytes: 12,
        mime_type: "text/markdown",
        text: "# Notes\n",
      } as never
    }
    if (method === "DELETE") return undefined as never
    throw new apiClient.ApiError(404, `Not mocked: ${path}`)
  })
  return calls
}

async function renderPage(url = "/files") {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return renderWithRouter(
    <QueryClientProvider client={client}>
      <SelectedWorkspaceProvider>
        <FilesPage />
      </SelectedWorkspaceProvider>
    </QueryClientProvider>,
    { url },
  )
}

const deletes = (calls: Call[]) =>
  calls.filter((call) => call.method === "DELETE")

describe("FilesPage", () => {
  beforeEach(() => {
    localStorage.clear()
  })
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("lists the folder being shown, folders first", async () => {
    mockApi()
    await renderPage()

    const table = await screen.findByRole("grid", { name: "My files" })
    expect(await within(table).findByText("skills")).toBeVisible()
    expect(within(table).getByText("AGENTS.md")).toBeVisible()
    expect(within(table).getByText("2 files")).toBeVisible()
  })

  it("follows the tree's pages so every folder shows", async () => {
    const calls = mockApi({
      pages: {
        "": { data: [entry("AGENTS.md")], next: "AGENTS.md" },
        "AGENTS.md": { data: [entry("skills/review/SKILL.md")] },
      },
    })
    await renderPage()

    const table = await screen.findByRole("grid", { name: "My files" })
    expect(await within(table).findByText("skills")).toBeVisible()
    expect(within(table).getByText("AGENTS.md")).toBeVisible()
    expect(calls.some((call) => call.path.endsWith("&cursor=AGENTS.md"))).toBe(
      true,
    )
    expect(screen.queryByText(/Showing the first/)).toBeNull()
  })

  it("says the list is cut short when the tree has more than it read", async () => {
    mockApi({ pages: { "": { data: FILES, has_more: true } } })
    await renderPage()

    expect(await screen.findByText(/Showing the first 3 files/)).toBeVisible()
  })

  it("says there is no workspace rather than loading forever", async () => {
    mockApi({ inWorkspace: false })
    await renderPage()

    expect(await screen.findByText("No workspace for files")).toBeVisible()
    expect(screen.queryByRole("grid")).toBeNull()
  })

  it("deletes a folder only after a dialog naming it and what it holds", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    await renderPage("/files?dir=skills/review")

    await screen.findByRole("grid", { name: "Files in skills/review/" })
    await user.click(
      await screen.findByRole("button", { name: "Delete folder…" }),
    )
    const dialog = await screen.findByRole("alertdialog", {
      name: "Delete folder",
    })
    expect(
      within(dialog).getByText(
        /skills\/review\/ and the 2 files in it are deleted/,
      ),
    ).toBeVisible()
    expect(deletes(calls)).toEqual([])

    await user.click(
      within(dialog).getByRole("button", { name: "Delete permanently" }),
    )
    await waitFor(() =>
      expect(deletes(calls)).toEqual([
        {
          path: `/workspace-files/folder?${TREE}&path=skills%2Freview`,
          method: "DELETE",
        },
      ]),
    )
  })

  it("deletes a file from its editor only after a dialog naming its path", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    await renderPage()

    const table = await screen.findByRole("grid", { name: "My files" })
    await user.click(await within(table).findByText("AGENTS.md"))
    await user.click(await screen.findByRole("button", { name: "Delete…" }))
    const dialog = await screen.findByRole("alertdialog", {
      name: "Delete file",
    })
    expect(within(dialog).getByText(/AGENTS\.md is deleted/)).toBeVisible()
    expect(deletes(calls)).toEqual([])

    await user.click(
      within(dialog).getByRole("button", { name: "Delete permanently" }),
    )
    await waitFor(() =>
      expect(deletes(calls)).toEqual([
        {
          path: `/workspace-files/content?${TREE}&path=AGENTS.md`,
          method: "DELETE",
        },
      ]),
    )
  })
})
