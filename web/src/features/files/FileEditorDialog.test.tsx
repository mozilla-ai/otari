import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { WorkspaceFileText } from "@/client"
import { FileEditorDialog } from "@/features/files/FileEditorDialog"
import * as apiClient from "@/shared/api/client"

const WORKSPACE = "77777777-7777-7777-7777-777777777777"

interface Call {
  path: string
  method: string
  body: unknown
}

function text(
  path: string,
  overrides: Partial<WorkspaceFileText> = {},
): WorkspaceFileText {
  return {
    path,
    bytes: 12,
    mime_type: "text/markdown",
    text: "# Notes\n",
    ...overrides,
  }
}

function mockApi(
  read: (path: string) => Promise<unknown> = async (path) => text(path),
): Call[] {
  const calls: Call[] = []
  vi.spyOn(apiClient, "apiFetch").mockImplementation(async (path, init) => {
    const method = (init?.method ?? "GET").toUpperCase()
    calls.push({ path, method, body: init?.body })
    const url = new URL(path, "http://test")
    const file = url.searchParams.get("path") ?? ""
    if (url.pathname === "/workspace-files/content" && method === "GET") {
      return (await read(file)) as never
    }
    if (method === "PUT" || method === "POST") {
      return { path: file } as never
    }
    throw new apiClient.ApiError(404, `Not mocked: ${path}`)
  })
  return calls
}

function renderEditor(
  props: Partial<Parameters<typeof FileEditorDialog>[0]> = {},
) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const onOpenChange = vi.fn()
  render(
    <QueryClientProvider client={client}>
      <FileEditorDialog
        workspaceId={WORKSPACE}
        path="notes.md"
        folders={["", "skills"]}
        paths={["notes.md", "skills/notes.md"]}
        isOpen
        onOpenChange={onOpenChange}
        {...props}
      />
    </QueryClientProvider>,
  )
  return { onOpenChange }
}

const writes = (calls: Call[]) => calls.filter((call) => call.method !== "GET")

describe("FileEditorDialog", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("holds Save and the editor back when the file could not be read", async () => {
    const calls = mockApi(async () => {
      throw new apiClient.ApiError(500, "The store is down.")
    })
    renderEditor()

    expect(await screen.findByText("The store is down.")).toBeVisible()
    expect(screen.getByRole("textbox", { name: "Content" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled()
    expect(screen.getByRole("button", { name: "Move…" })).toBeDisabled()
    expect(writes(calls)).toEqual([])
  })

  it("saves an edited file to its own path", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderEditor()

    const editor = await screen.findByRole("textbox", { name: "Content" })
    await waitFor(() => expect(editor).toHaveValue("# Notes\n"))
    await user.type(editor, "More.")
    await user.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() =>
      expect(writes(calls)).toEqual([
        {
          path: `/workspace-files/content?workspace_id=${WORKSPACE}&path=notes.md`,
          method: "PUT",
          body: JSON.stringify({ content: "# Notes\nMore." }),
        },
      ]),
    )
  })

  it("asks before Escape discards an edit, and holds Move while dirty", async () => {
    mockApi()
    const user = userEvent.setup()
    const { onOpenChange } = renderEditor()

    const editor = await screen.findByRole("textbox", { name: "Content" })
    await waitFor(() => expect(editor).toHaveValue("# Notes\n"))
    expect(screen.getByRole("button", { name: "Move…" })).toBeEnabled()
    await user.type(editor, "Draft")
    expect(screen.getByRole("button", { name: "Move…" })).toBeDisabled()

    await user.keyboard("{Escape}")
    expect(await screen.findByText("Unsaved changes")).toBeVisible()
    expect(onOpenChange).not.toHaveBeenCalledWith(false)
    await user.click(screen.getByRole("button", { name: "Keep editing" }))
    expect(editor).toHaveValue("# Notes\nDraft")
  })

  it("opens read-only where the tree is not the caller's to change", async () => {
    const calls = mockApi()
    renderEditor({ writable: false, shared: true })

    const editor = await screen.findByRole("textbox", { name: "Content" })
    await waitFor(() => expect(editor).toHaveValue("# Notes\n"))
    expect(editor).toHaveAttribute("readonly")
    expect(screen.queryByRole("button", { name: "Save" })).toBeNull()
    expect(screen.queryByRole("button", { name: "Delete…" })).toBeNull()
    expect(screen.getAllByRole("button", { name: "Close" })).toHaveLength(2)
    expect(writes(calls)).toEqual([])
  })

  it("offers a download for a file that is not text", async () => {
    mockApi(async (path) =>
      text(path, { mime_type: "image/png", bytes: 2048, text: null }),
    )
    renderEditor({ path: "logo.png" })

    expect(
      await screen.findByText(
        "This file is image/png, which can't be shown here. Download it to open it.",
      ),
    ).toBeVisible()
    expect(screen.getByRole("button", { name: "Download" })).toBeVisible()
    expect(screen.queryByRole("textbox")).toBeNull()
    expect(screen.queryByRole("button", { name: "Save" })).toBeNull()
  })

  it("says a text file over the editor's limit is too large rather than not text", async () => {
    mockApi(async (path) => text(path, { bytes: 2 * 1024 * 1024, text: null }))
    renderEditor({ path: "big.md" })

    expect(await screen.findByText(/too large to edit here/)).toBeVisible()
  })

  it("confirms before a new file replaces one already at its path", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderEditor({ path: "" })

    await user.type(screen.getByRole("textbox", { name: "Name" }), "notes.md")
    await user.type(screen.getByRole("textbox", { name: "Body" }), "New.")
    await user.click(screen.getByRole("button", { name: "Save" }))

    expect(
      await screen.findByText(/notes\.md already exists\. Saving replaces it/),
    ).toBeVisible()
    expect(writes(calls)).toEqual([])

    await user.click(screen.getByRole("button", { name: "Replace file" }))
    await waitFor(() => expect(writes(calls)).toHaveLength(1))
    expect(writes(calls)[0]?.method).toBe("PUT")
  })

  it("confirms before a move replaces the file at its destination", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderEditor()

    const editor = await screen.findByRole("textbox", { name: "Content" })
    await waitFor(() => expect(editor).toHaveValue("# Notes\n"))
    await user.click(screen.getByRole("button", { name: "Move…" }))
    await user.click(
      await screen.findByRole("button", { name: /Move to folder/ }),
    )
    await user.click(await screen.findByRole("option", { name: "skills/" }))
    const dialog = screen.getByRole("dialog")
    await user.click(within(dialog).getByRole("button", { name: "Move" }))

    expect(
      await screen.findByText(
        /skills\/notes\.md already exists\. Moving replaces it/,
      ),
    ).toBeVisible()
    expect(writes(calls)).toEqual([])

    await user.click(screen.getByRole("button", { name: "Replace and move" }))
    await waitFor(() =>
      expect(writes(calls)).toEqual([
        {
          path: `/workspace-files/move?workspace_id=${WORKSPACE}`,
          method: "POST",
          body: JSON.stringify({ path: "notes.md", to: "skills/notes.md" }),
        },
      ]),
    )
  })
})
