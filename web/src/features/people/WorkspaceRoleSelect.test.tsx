import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { WorkspaceRoleSelect } from "@/features/people/WorkspaceRoleSelect"
import { AppProviders } from "@/tests/providers"
import { pickOption, selectTrigger } from "@/tests/select"

afterEach(() => vi.restoreAllMocks())

function select(userId: string, name: string, workspaceId = "ws-platform") {
  return (
    <AppProviders>
      <WorkspaceRoleSelect
        name={name}
        userId={userId}
        orgRole="member"
        currentRole="admin"
        workspaceId={workspaceId}
        workspaceName="Platform"
      />
    </AppProviders>
  )
}

describe("WorkspaceRoleSelect", () => {
  it("stays open, and keeps the select locked, until a confirmed change settles", async () => {
    const user = userEvent.setup()
    let settle = () => {}
    const patched = vi.fn()
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_input, init) => {
      if (init?.method === "PATCH") {
        patched()
        await new Promise<void>((resolve) => {
          settle = resolve
        })
      }
      return Response.json({
        id: "wm-wei",
        workspace_id: "ws-platform",
        user_id: "user-wei",
        role: "viewer",
        status: "active",
      })
    })
    render(select("user-wei", "Wei"))
    await pickOption(user, "Workspace role for Wei", "Viewer")
    const confirm = await screen.findByRole("alertdialog")
    await user.click(
      within(confirm).getByRole("button", { name: "Make viewer" }),
    )
    await waitFor(() => expect(patched).toHaveBeenCalledTimes(1))

    await user.keyboard("{Escape}")
    expect(screen.getByRole("alertdialog")).toBeVisible()
    // Behind the open dialog, so out of the accessibility tree for now.
    expect(
      screen.getByRole("button", {
        name: /Workspace role for Wei/,
        hidden: true,
      }),
    ).toBeDisabled()

    settle()
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
    expect(selectTrigger("Workspace role for Wei")).toBeEnabled()
  })

  it("drops a refusal when the select moves on to another workspace", async () => {
    const user = userEvent.setup()
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      Response.json({ detail: "The last admin stays" }, { status: 409 }),
    )
    const { rerender } = render(select("user-wei", "Wei"))
    await pickOption(user, "Workspace role for Wei", "Member")
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The last admin stays",
    )

    rerender(select("user-wei", "Wei", "ws-research"))

    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
  })

  it("drops a confirmation when the select moves on to someone else", async () => {
    const user = userEvent.setup()
    const fetch = vi.spyOn(globalThis, "fetch")
    const { rerender } = render(select("user-wei", "Wei"))
    await pickOption(user, "Workspace role for Wei", "Viewer")
    expect(await screen.findByRole("alertdialog")).toHaveTextContent(
      "Make Wei a viewer of Platform?",
    )

    rerender(select("user-ana", "Ana"))
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
    expect(fetch).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.objectContaining({ method: "PATCH" }),
    )
  })
})
