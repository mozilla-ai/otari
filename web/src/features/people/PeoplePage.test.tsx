import { Outlet } from "@tanstack/react-router"
import { act, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { MailReadiness, OrganizationMember } from "@/client"
import { PeoplePage } from "@/features/people/PeoplePage"
import { API_ROOT } from "@/shared/api/client"
import {
  SelectedWorkspaceProvider,
  useSelectedWorkspace,
} from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationMember,
  SURFACES,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

type Role = NonNullable<
  NonNullable<Parameters<typeof organizationContext>[0]>["role"]
>

const NAMES: Record<string, string> = {
  "ws-platform": "Platform",
  "ws-mobile": "Mobile",
}

function person(
  name: string,
  placements: [string, string][],
  overrides: Partial<OrganizationMember> = {},
): OrganizationMember {
  return organizationMember({
    organization_member_id: `om-${name}`,
    user_id: `login-${name}`,
    attribution_user_id: `user-${name}`,
    email: `${name.toLowerCase()}@mozilla.ai`,
    full_name: name,
    role: "member",
    status: "active",
    created_at: "2026-11-01T00:00:00Z",
    workspaces: placements.map(([workspaceId, role]) => ({
      workspace_id: workspaceId,
      workspace_name: NAMES[workspaceId],
      workspace_member_id: `wm-${name}-${workspaceId}`,
      role,
    })),
    ...overrides,
  })
}

interface Call {
  method: string
  path: string
  search: string
  body: unknown
}

async function renderPeople(
  role: Role,
  selected = "ws-platform",
  {
    hasTraces = true,
    mail = "delivers" as MailReadiness,
    workspaceRole = "member",
    contextFails = false,
    rosterFails = false,
    members = [
      person("Wei", [["ws-platform", "member"]]),
      person("Hana", [["ws-mobile", "member"]]),
    ],
  } = {},
) {
  window.localStorage.setItem("otari.dashboard.selectedWorkspace", selected)
  const roster = [...members]
  const calls: Call[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = new URL(String(input), "http://localhost")
    const path = url.pathname.slice(
      new URL(API_ROOT, "http://localhost").pathname.length,
    )
    const method = init?.method ?? "GET"
    const body = init?.body ? JSON.parse(String(init.body)) : undefined
    calls.push({ method, path, search: url.search, body })
    const paged = (data: unknown[]) =>
      Response.json({ data, count: data.length })
    const placement = path.match(/^\/workspaces\/([^/]+)\/members\/([^/]+)$/)
    if (placement) {
      const [, workspaceId, userId] = placement
      const index = roster.findIndex((one) => one.user_id === userId)
      const one = roster[index]
      const others = (one.workspaces ?? []).filter(
        (place) => place.workspace_id !== workspaceId,
      )
      const newRole = url.searchParams.get("role") ?? "member"
      roster[index] = {
        ...one,
        workspaces:
          method === "DELETE"
            ? others
            : [
                ...others,
                {
                  workspace_id: workspaceId,
                  workspace_name: NAMES[workspaceId],
                  workspace_member_id: `wm-${userId}`,
                  role: newRole,
                },
              ],
      }
      return Response.json(
        method === "DELETE"
          ? { message: "ok" }
          : {
              id: `wm-${userId}`,
              workspace_id: workspaceId,
              user_id: userId,
              role: newRole,
              status: "active",
            },
        { status: method === "POST" ? 201 : 200 },
      )
    }
    if (contextFails && path === "/organizations/me") {
      return Response.json({ detail: "Context is down" }, { status: 500 })
    }
    if (rosterFails && path === "/organizations/me/members") {
      return Response.json({ detail: "Roster is down" }, { status: 500 })
    }
    switch (path) {
      case "/organizations/me":
        return Response.json(
          organizationContext({
            role,
            deployment_operator: false,
            workspace_memberships: [
              {
                workspace_id: "ws-platform",
                name: "Platform",
                role: workspaceRole,
              },
              {
                workspace_id: "ws-mobile",
                name: "Mobile",
                role: workspaceRole,
              },
            ],
          }),
        )
      case "/organizations/me/members":
        return paged(roster)
      case "/organizations/me/member-invitations/bulk":
        return Response.json({
          invited: body.emails.map((email: string) => ({
            invitation_id: `inv-${email}`,
            organization_member_id: `om-${email}`,
            email,
            role: body.role,
            status: "invited",
            mail_sent: true,
            mail_limited: false,
            expires_at: "2026-12-22T00:00:00Z",
            created_at: "2026-12-15T00:00:00Z",
          })),
          failed: [],
        })
      case "/organizations/me/traces":
        return Response.json({ items: [], total: 0 })
      case "/organizations/me/keys":
        return Response.json([])
      case "/organizations/me/usage/summary":
        return Response.json({
          totals: { cost: 0, request_count: 0, error_count: 0 },
          series: [],
          groups: [],
        })
      default:
        return paged([])
    }
  })
  renderWithRouter(<PeoplePage />, {
    url: "/people",
    shell: (
      <Provider>
        <DeploymentProvider
          value={bootstrap({
            mail,
            ...(hasTraces ? { surfaces: [...SURFACES, "traces"] } : {}),
          })}
        >
          <SelectedWorkspaceProvider>
            <SelectionHandle />
            <Outlet />
          </SelectedWorkspaceProvider>
        </DeploymentProvider>
      </Provider>
    ),
  })
  return { calls }
}

// The switcher lives in the shell, not on this page; this hands a test its
// `select`, so a test can move the selection the way the switcher would.
const selection: { select: (workspaceId: string) => void } = {
  select: () => {},
}
function SelectionHandle() {
  selection.select = useSelectedWorkspace().select
  return null
}

const writes = (calls: Call[]) => calls.filter((call) => call.method !== "GET")

describe("People", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("lists only the people of the selected workspace", async () => {
    await renderPeople("owner", "ws-mobile")
    const table = await screen.findByRole("grid", { name: "People" })
    expect(await within(table).findByText("Hana")).toBeVisible()
    expect(within(table).queryByText("Wei")).toBeNull()
  })

  it("follows the workspace when another is selected", async () => {
    await renderPeople("owner", "ws-platform")
    const table = await screen.findByRole("grid", { name: "People" })
    expect(await within(table).findByText("Wei")).toBeVisible()
    expect(within(table).queryByText("Hana")).toBeNull()
  })

  it("shows the workspace role, not the organization role", async () => {
    await renderPeople("owner", "ws-platform", {
      members: [person("Ana", [["ws-platform", "member"]], { role: "admin" })],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    const row = (await within(table).findByText("Ana")).closest("[role=row]")
    expect(
      within(table).getByRole("columnheader", { name: "Workspace role" }),
    ).toBeVisible()
    expect(within(row as HTMLElement).getByText("Member")).toBeVisible()
    expect(within(row as HTMLElement).queryByText("Admin")).toBeNull()
  })

  it("notes under the workspace role that an organization viewer is read-only", async () => {
    await renderPeople("owner", "ws-platform", {
      members: [
        person("Vera", [["ws-platform", "member"]], { role: "viewer" }),
        person("Ana", [["ws-platform", "member"]]),
      ],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    const vera = (await within(table).findByText("Vera")).closest("[role=row]")
    const ana = within(table).getByText("Ana").closest("[role=row]")
    expect(
      within(vera as HTMLElement).getByText("Organization viewer, read-only"),
    ).toBeVisible()
    expect(
      within(ana as HTMLElement).queryByText(/Organization viewer/),
    ).toBeNull()
  })

  it("warns that a change to Viewer turns off the keys they created", async () => {
    const user = userEvent.setup()
    await renderPeople("owner")
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Wei")
    await user.click(
      within(table).getByRole("button", { name: "Actions for Wei" }),
    )
    await user.click(
      await screen.findByRole("menuitem", { name: /Change workspace role/ }),
    )
    const dialog = await screen.findByRole("dialog")
    const warning = /API keys they created in Platform stop working/
    expect(within(dialog).queryByText(warning)).toBeNull()
    await user.click(within(dialog).getByRole("radio", { name: /^Viewer/ }))
    expect(within(dialog).getByText(warning)).toBeVisible()
    await user.click(within(dialog).getByRole("radio", { name: /^Admin/ }))
    expect(within(dialog).queryByText(warning)).toBeNull()
  })

  it("says an organization admin keeps creating keys as a workspace Viewer", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      members: [person("Ada", [["ws-platform", "member"]], { role: "admin" })],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Ada")
    await user.click(
      within(table).getByRole("button", { name: "Actions for Ada" }),
    )
    await user.click(
      await screen.findByRole("menuitem", { name: /Change workspace role/ }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(within(dialog).getByRole("radio", { name: /^Viewer/ }))
    expect(
      within(dialog).getByText(
        /stop working.*As an organization Admin, they can still create new ones here\./s,
      ),
    ).toBeVisible()
    await user.click(
      within(dialog).getByRole("button", { name: "Change role" }),
    )
    const row = (await within(table).findByText("Ada")).closest("[role=row]")
    expect(
      await within(row as HTMLElement).findByText(
        "Organization admin, creates API keys",
      ),
    ).toBeVisible()
  })

  it("lists someone invited to the workspace with the role they will get", async () => {
    await renderPeople("owner", "ws-platform", {
      members: [
        person("Li", [], {
          status: "invited",
          invitation_id: "inv-li",
          pending_workspaces: [{ workspace_id: "ws-platform", role: "admin" }],
        }),
      ],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    const row = (await within(table).findByText("Li")).closest("[role=row]")
    expect(within(row as HTMLElement).getByText("Admin")).toBeVisible()
    expect(within(row as HTMLElement).getByText("Invited")).toBeVisible()
  })

  it("shows an expired invitation as such, still revocable", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      members: [
        person("Li", [], {
          status: "invited",
          invitation_id: "inv-li",
          invitation_expires_at: "2020-01-01T00:00:00Z",
          pending_workspaces: [{ workspace_id: "ws-platform", role: "admin" }],
        }),
      ],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    const row = (await within(table).findByText("Li")).closest("[role=row]")
    expect(
      within(row as HTMLElement).getByText("Invitation expired"),
    ).toBeVisible()
    expect(within(row as HTMLElement).queryByText("Invited")).toBeNull()
    await user.click(
      within(table).getByRole("button", { name: "Actions for Li" }),
    )
    expect(
      await screen.findByRole("menuitem", { name: /Revoke invitation/ }),
    ).toBeVisible()
  })

  it("adds an existing organization member to the workspace as Admin", async () => {
    // Kevin's case: an organization admin adds Toto, already in the
    // organization but not in this workspace, as an admin of it.
    const user = userEvent.setup()
    const { calls } = await renderPeople("admin", "ws-platform", {
      members: [
        person("Kevin", [["ws-platform", "owner"]], { role: "admin" }),
        person("Toto", [["ws-mobile", "member"]]),
      ],
      workspaceRole: "owner",
    })
    await screen.findByRole("grid", { name: "People" })

    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await user.type(
      within(dialog).getByRole("textbox", { name: "Email addresses" }),
      "toto@mozilla.ai",
    )
    await user.click(within(dialog).getByRole("radio", { name: /^Admin/ }))
    await user.click(within(dialog).getByRole("button", { name: "Add" }))

    const result = await screen.findByRole("dialog", {
      name: "Added to Platform",
    })
    expect(within(result).getByText("toto@mozilla.ai")).toBeVisible()
    expect(within(result).getByText("Added")).toBeVisible()
    expect(writes(calls)).toEqual([
      {
        method: "POST",
        path: "/workspaces/ws-platform/members/login-Toto",
        search: "?role=admin",
        body: undefined,
      },
    ])

    await user.click(within(result).getByRole("button", { name: "Done" }))
    const table = screen.getByRole("grid", { name: "People" })
    const row = (await within(table).findByText("Toto")).closest("[role=row]")
    await waitFor(() =>
      expect(within(row as HTMLElement).getByText("Admin")).toBeVisible(),
    )
  })

  it("invites a new address into the workspace, as a member of the organization", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("admin", "ws-platform", {
      workspaceRole: "owner",
    })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog")
    await user.type(
      within(dialog).getByRole("textbox", { name: "Email addresses" }),
      "new@example.com wei@mozilla.ai",
    )
    await user.click(within(dialog).getByRole("radio", { name: /^Admin/ }))
    await user.click(
      within(dialog).getByRole("button", { name: "Add 2 people" }),
    )

    const result = await screen.findByRole("dialog", {
      name: "Added to Platform",
    })
    expect(within(result).getByText("Invited")).toBeVisible()
    expect(within(result).getByText("Already here")).toBeVisible()
    expect(writes(calls)).toEqual([
      expect.objectContaining({
        method: "POST",
        path: "/organizations/me/member-invitations/bulk",
        body: {
          emails: ["new@example.com"],
          role: "member",
          workspace_assignments: [
            { workspace_id: "ws-platform", role: "admin" },
          ],
        },
      }),
    ])
  })

  it("closes an Add people draft when the selected workspace changes", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      members: [person("Toto", [["ws-mobile", "member"]])],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await user.type(
      within(dialog).getByRole("textbox", { name: "Email addresses" }),
      "toto@mozilla.ai",
    )
    await user.click(within(dialog).getByRole("radio", { name: /^Admin/ }))

    act(() => selection.select("ws-mobile"))

    // The draft for Platform is gone, not retargeted at Mobile.
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: /^Add people to / }),
      ).toBeNull(),
    )
    expect(writes(calls)).toEqual([])
    // Opened again, it is a fresh draft for the workspace now selected.
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const fresh = await screen.findByRole("dialog", {
      name: "Add people to Mobile",
    })
    expect(
      within(fresh).getByRole("textbox", { name: "Email addresses" }),
    ).toHaveValue("")
  })

  it("tells a workspace admin that an organization manager has to invite someone new", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
    })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog")
    await user.type(
      within(dialog).getByRole("textbox", { name: "Email addresses" }),
      "new@example.com",
    )
    await user.click(within(dialog).getByRole("button", { name: "Add" }))

    const result = await screen.findByRole("dialog", {
      name: "0 of 1 added to Platform",
    })
    expect(
      within(result).getByText(
        /An organization owner or admin has to invite them/,
      ),
    ).toBeVisible()
    expect(writes(calls)).toEqual([])
  })

  it("changes a workspace role from the row menu", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner")
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Wei")
    await user.click(
      within(table).getByRole("button", { name: "Actions for Wei" }),
    )
    await user.click(
      await screen.findByRole("menuitem", { name: /Change workspace role/ }),
    )
    const dialog = await screen.findByRole("dialog", {
      name: "Wei’s role in Platform",
    })
    await user.click(within(dialog).getByRole("radio", { name: /^Viewer/ }))
    await user.click(
      within(dialog).getByRole("button", { name: "Change role" }),
    )

    await waitFor(() =>
      expect(writes(calls)).toEqual([
        expect.objectContaining({
          method: "PATCH",
          path: "/workspaces/ws-platform/members/login-Wei",
          search: "?role=viewer",
        }),
      ]),
    )
  })

  it("removes someone from the workspace only", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner")
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Wei")
    await user.click(
      within(table).getByRole("button", { name: "Actions for Wei" }),
    )
    expect(
      screen.queryByRole("menuitem", { name: /Remove from organization/ }),
    ).toBeNull()
    await user.click(
      await screen.findByRole("menuitem", { name: /Remove from workspace/ }),
    )
    const dialog = await screen.findByRole("alertdialog")
    expect(
      within(dialog).getByText(/They stay in the organization/),
    ).toBeVisible()
    await user.click(
      within(dialog).getByRole("button", { name: "Remove from workspace" }),
    )

    await waitFor(() =>
      expect(writes(calls)).toEqual([
        expect.objectContaining({
          method: "DELETE",
          path: "/workspaces/ws-platform/members/login-Wei",
        }),
      ]),
    )
    // The removal turned off their keys on the server, so the keys read again.
    const removedAt = calls.findIndex((call) => call.method === "DELETE")
    await waitFor(() =>
      expect(
        calls
          .slice(removedAt)
          .some((call) => call.path === "/organizations/me/keys"),
      ).toBe(true),
    )
  })

  it("keeps Add people closed until the roster is read", async () => {
    await renderPeople("owner", "ws-platform", { rosterFails: true })
    expect(
      await screen.findByText("Roster is down", {}, { timeout: 10_000 }),
    ).toBeVisible()
    expect(screen.getByRole("button", { name: "Add people" })).toBeDisabled()
  }, 15_000)

  it("shows a context that could not be read as an error, not as no workspace", async () => {
    await renderPeople("owner", "ws-platform", { contextFails: true })
    expect(
      await screen.findByText("Context is down", {}, { timeout: 10_000 }),
    ).toBeVisible()
    expect(screen.queryByText("No workspace selected")).toBeNull()
  }, 15_000)

  it("offers no row menu to someone who does not manage the workspace", async () => {
    await renderPeople("member")
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Wei")
    expect(
      within(table).queryByRole("button", { name: /Actions for/ }),
    ).toBeNull()
    expect(screen.queryByRole("button", { name: "Add people" })).toBeNull()
  })

  it("points an organization manager at Members & roles", async () => {
    await renderPeople("admin")
    expect(
      await screen.findByRole("link", { name: "Members & roles" }),
    ).toHaveAttribute("href", "/organization/members")
  })

  it("counts each person's sessions where the deployment records them", async () => {
    await renderPeople("member")
    const table = await screen.findByRole("grid", { name: "People" })
    expect(await within(table).findByText("Wei")).toBeVisible()
    expect(
      within(table).getByRole("columnheader", { name: "Sessions" }),
    ).toBeVisible()
    expect(
      screen.getByText(/You see spend and sessions in your own workspaces/),
    ).toBeVisible()
    expect(screen.queryByRole("link", { name: "Members & roles" })).toBeNull()
  })

  it("has no Sessions column where the deployment records none", async () => {
    await renderPeople("member", "ws-platform", { hasTraces: false })
    const table = await screen.findByRole("grid", { name: "People" })
    expect(await within(table).findByText("Wei")).toBeVisible()
    expect(
      within(table).queryByRole("columnheader", { name: "Sessions" }),
    ).toBeNull()
    expect(screen.queryByText(/traces/i)).toBeNull()
  })
})
