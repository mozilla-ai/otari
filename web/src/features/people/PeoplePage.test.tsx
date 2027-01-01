import { Outlet } from "@tanstack/react-router"
import { act, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import type {
  MailReadiness,
  OrganizationInvitation,
  OrganizationMember,
  OrganizationSpendCeiling,
  TraceSummary,
} from "@/client"
import { memberRowKey } from "@/features/organization/roles"
import { PeoplePage } from "@/features/people/PeoplePage"
import { PersonPage } from "@/features/people/PersonPage"
import { API_ROOT } from "@/shared/api/client"
import {
  SelectedWorkspaceProvider,
  useSelectedWorkspace,
} from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  organizationContext,
  organizationInvitation,
  organizationMember,
  organizationSpendCeiling,
  SURFACES,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"
import { pickOption, selectTrigger } from "@/tests/select"
import { traceSummary } from "@/tests/traceFixtures"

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
    roleChangeFails = false,
    removeFails = false,
    isInMobile = true,
    personId = undefined as string | undefined,
    sessions = [] as TraceSummary[],
    sessionsRead = "answers" as "answers" | "hangs" | "fails",
    hasMoreSessions = false,
    ceilings = [] as OrganizationSpendCeiling[],
    members = [
      person("Wei", [["ws-platform", "member"]]),
      person("Hana", [["ws-mobile", "member"]]),
    ],
    invitations = [] as OrganizationInvitation[],
    // Addresses someone else invites between the dialog's lookup and submit.
    invitedMeanwhile = [] as string[],
    // "held" answers once the test calls `releaseResend`.
    resend = "answers" as "answers" | "hangs" | "fails" | "held",
    // "held-fails" refuses once the test calls `releaseCancel`.
    cancel = "answers" as "answers" | "held-fails",
    // Invite answers once the test calls `releaseInvite`.
    isInviteHeld = false,
  } = {},
) {
  window.localStorage.setItem("otari.dashboard.selectedWorkspace", selected)
  const roster = [...members]
  const held = [...invitations]
  const calls: Call[] = []
  let releaseResend = () => {}
  let releaseCancel = () => {}
  let releaseInvite = () => {}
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
    if (placement && method === "DELETE" && removeFails) {
      return Response.json({ detail: "Not allowed" }, { status: 403 })
    }
    if (placement && method === "PATCH" && roleChangeFails) {
      return Response.json({ detail: "Not allowed" }, { status: 403 })
    }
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
    const invitationAt = path.match(
      /^\/organizations\/me\/member-invitations\/([^/]+)(\/resend)?$/,
    )
    if (invitationAt && invitationAt[1] !== "bulk") {
      const index = held.findIndex((one) => one.id === invitationAt[1])
      if (method === "DELETE" && cancel === "held-fails") {
        return new Promise<Response>((resolve) => {
          releaseCancel = () =>
            resolve(
              Response.json(
                { detail: "This invitation was already answered." },
                { status: 409 },
              ),
            )
        })
      }
      if (method === "DELETE") {
        held.splice(index, 1)
        return new Response(null, { status: 204 })
      }
      if (resend === "hangs") return new Promise<Response>(() => {})
      if (resend === "held") {
        const answer = {
          accept_link: `/accept-invitation#token=${index}`,
          email: held[index].email,
          invitation: held[index],
        }
        return new Promise<Response>((resolve) => {
          releaseResend = () => resolve(Response.json(answer))
        })
      }
      if (resend === "fails") {
        return Response.json(
          { detail: "This invitation cannot be sent again yet." },
          { status: 409 },
        )
      }
      return Response.json({
        accept_link:
          mail === "delivers" ? null : `/accept-invitation#token=${index}`,
        email: held[index].email,
        invitation: held[index],
      })
    }
    if (path === "/organizations/me/member-invitations") {
      // The server's own filter: invitations that bring someone into the
      // workspace, and those to the addresses asked about.
      const workspaceId = url.searchParams.get("workspace_id")
      const emails = url.searchParams.getAll("email")
      const found = held.filter(
        (one) =>
          (workspaceId === null ||
            one.role === "owner" ||
            one.role === "admin" ||
            one.workspaces.some(
              (place) => place.workspace_id === workspaceId,
            )) &&
          (emails.length === 0 || emails.includes(one.email)),
      )
      return paged(found)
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
              ...(isInMobile
                ? [
                    {
                      workspace_id: "ws-mobile",
                      name: "Mobile",
                      role: workspaceRole,
                    },
                  ]
                : []),
            ],
            workspaces: [
              {
                workspace_id: "ws-platform",
                name: "Platform",
                role: workspaceRole,
                inherited: false,
              },
              {
                workspace_id: "ws-mobile",
                name: "Mobile",
                role: isInMobile ? workspaceRole : "admin",
                inherited: !isInMobile,
              },
            ],
          }),
        )
      case "/organizations/me/members":
        return paged(roster)
      case "/organizations/me/member-invitations/bulk": {
        const raced = body.emails.filter((email: string) =>
          invitedMeanwhile.includes(email),
        )
        for (const email of raced) {
          held.push(
            organizationInvitation({
              id: `inv-${email}`,
              email,
              role: "member",
            }),
          )
        }
        const answer = () =>
          Response.json({
            issued: body.emails
              .filter((email: string) => !raced.includes(email))
              .map((email: string) => ({
                accept_link: null,
                email,
                invitation: {
                  id: `inv-${email}`,
                  email,
                  role: body.role,
                  state: "pending",
                  created_at: "2026-12-15T00:00:00Z",
                  expires_at: "2026-12-22T00:00:00Z",
                  resend: { available_at: null, refusal: null },
                  workspaces: [],
                },
              })),
            refused: raced.map((email: string) => ({
              email,
              code: null,
              detail: `${email} already has an invitation to this organization. Resend it, or cancel it to invite with other terms.`,
            })),
          })
        if (!isInviteHeld) return answer()
        return new Promise<Response>((resolve) => {
          releaseInvite = () => resolve(answer())
        })
      }
      case "/organizations/me/traces":
        if (sessionsRead === "hangs") return new Promise<Response>(() => {})
        if (sessionsRead === "fails") {
          return Response.json({ detail: "Traces are down" }, { status: 500 })
        }
        return Response.json({ items: sessions, has_more: hasMoreSessions })
      case "/organizations/me/spend-ceilings":
        return paged(ceilings)
      case "/organizations/me/traces/count/by-user":
        return Response.json({ items: [] })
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
  renderWithRouter(
    personId ? <PersonPage personId={personId} /> : <PeoplePage />,
    {
      url: personId ? `/people/${personId}` : "/people",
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
    },
  )
  return {
    calls,
    releaseResend: () => releaseResend(),
    releaseCancel: () => releaseCancel(),
    releaseInvite: () => releaseInvite(),
  }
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

/** Type into Add people's one field and take the first row it offers. */
async function addEntry(
  user: ReturnType<typeof userEvent.setup>,
  dialog: HTMLElement,
  text: string,
) {
  const field = within(dialog).getByRole("combobox", { name: "People" })
  await user.click(field)
  await user.type(field, text)
  await user.keyboard("{Enter}")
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

    act(() => selection.select("ws-mobile"))

    const roster = screen.getByRole("grid", { name: "People" })
    expect(await within(roster).findByText("Hana")).toBeVisible()
    expect(within(roster).queryByText("Wei")).toBeNull()
  })

  it("shows the workspace role, not the organization role", async () => {
    await renderPeople("owner", "ws-platform", {
      members: [person("Ana", [["ws-platform", "admin"]], { role: "member" })],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Ana")
    expect(
      within(table).getByRole("columnheader", { name: "Workspace role" }),
    ).toBeVisible()
    expect(selectTrigger("Workspace role for Ana", table)).toHaveTextContent(
      "Admin",
    )
  })

  it("names an organization admin as such, with no workspace role to change", async () => {
    const user = userEvent.setup()
    // A workspace admin who is a plain member of the organization: the server
    // refuses them both changes on an organization admin.
    await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
      members: [
        person("Ada", [["ws-platform", "viewer"]], { role: "admin" }),
        person("Wei", [["ws-platform", "member"]]),
      ],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    const ada = (await within(table).findByText("Ada")).closest("[role=row]")
    expect(
      within(ada as HTMLElement).getByText("Organization admin"),
    ).toBeVisible()
    expect(within(ada as HTMLElement).queryByText("Viewer")).toBeNull()
    expect(
      within(table).queryByRole("button", { name: /Workspace role for Ada/ }),
    ).toBeNull()
    expect(
      within(table).queryByRole("button", { name: "Actions for Ada" }),
    ).toBeNull()
    // A plain member's row is unchanged.
    expect(selectTrigger("Workspace role for Wei", table)).toBeVisible()
    await user.click(
      within(table).getByRole("button", { name: "Actions for Wei" }),
    )
    expect(
      await screen.findByRole("menuitem", { name: /Remove from workspace/ }),
    ).toBeVisible()
  })

  it("shows the caller's own workspace role as text, with no way to remove themselves", async () => {
    // A workspace-only admin who demoted or removed themselves would lose the
    // workspace in one click; someone else has to do it.
    const user = userEvent.setup()
    await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
      members: [
        person("Me", [["ws-platform", "admin"]], {
          organization_member_id: "22222222-2222-2222-2222-222222222222",
        }),
        person("Wei", [["ws-platform", "member"]]),
      ],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    const mine = (await within(table).findByText("Me")).closest("[role=row]")
    expect(within(mine as HTMLElement).getByText("Admin")).toBeVisible()
    expect(
      within(table).queryByRole("button", { name: /Workspace role for Me/ }),
    ).toBeNull()
    expect(
      within(table).queryByRole("button", { name: "Actions for Me" }),
    ).toBeNull()
    // Everyone else's row still has both.
    expect(selectTrigger("Workspace role for Wei", table)).toBeVisible()
    await user.click(
      within(table).getByRole("button", { name: "Actions for Wei" }),
    )
    expect(
      await screen.findByRole("menuitem", { name: /Remove from workspace/ }),
    ).toBeVisible()
  })

  it("shows the caller's own role as text on their person page", async () => {
    const me = person("Me", [["ws-platform", "admin"]], {
      organization_member_id: "22222222-2222-2222-2222-222222222222",
    })
    await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
      members: [me],
      personId: memberRowKey(me),
    })
    expect(await screen.findByText(/Admin in Platform/)).toBeVisible()
    expect(
      screen.queryByRole("button", { name: /Role in Platform/ }),
    ).toBeNull()
    expect(
      screen.queryByRole("button", { name: "Remove from workspace" }),
    ).toBeNull()
  })

  it("names an organization owner as such on their person page, with nothing a workspace admin can do", async () => {
    const owner = person("Olu", [["ws-platform", "member"]], { role: "owner" })
    await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
      members: [owner],
      personId: memberRowKey(owner),
    })
    expect(await screen.findByText(/Organization owner/)).toBeVisible()
    expect(screen.queryByText(/Member in Platform/)).toBeNull()
    expect(
      screen.queryByRole("button", { name: /Role in Platform/ }),
    ).toBeNull()
    expect(
      screen.queryByRole("button", { name: "Remove from workspace" }),
    ).toBeNull()
  })

  it("offers the role select on someone else's person page", async () => {
    const wei = person("Wei", [["ws-platform", "member"]])
    await renderPeople("owner", "ws-platform", {
      members: [wei],
      personId: memberRowKey(wei),
    })
    expect(
      await screen.findByRole("button", { name: /Role in Platform/ }),
    ).toHaveTextContent("Member")
    expect(
      screen.getByRole("button", { name: "Remove from workspace" }),
    ).toBeVisible()
  })

  it("forgets a refused removal once its dialog closes", async () => {
    const user = userEvent.setup()
    const wei = person("Wei", [["ws-platform", "member"]])
    await renderPeople("owner", "ws-platform", {
      members: [wei],
      personId: memberRowKey(wei),
      removeFails: true,
    })
    const openDialog = async () => {
      await user.click(
        await screen.findByRole("button", { name: "Remove from workspace" }),
      )
      return screen.findByRole("alertdialog")
    }
    const dialog = await openDialog()
    await user.click(
      within(dialog).getByRole("button", { name: "Remove from workspace" }),
    )
    expect(await within(dialog).findByText("Not allowed")).toBeVisible()
    await user.click(within(dialog).getByRole("button", { name: "Cancel" }))
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())

    expect(within(await openDialog()).queryByText("Not allowed")).toBeNull()
  })

  it("shows the workspace role as text to someone who cannot change it", async () => {
    await renderPeople("member", "ws-platform", {
      members: [person("Ana", [["ws-platform", "admin"]])],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    const row = (await within(table).findByText("Ana")).closest("[role=row]")
    expect(within(row as HTMLElement).getByText("Admin")).toBeVisible()
    expect(
      within(row as HTMLElement).queryByRole("button", {
        name: /Workspace role for/,
      }),
    ).toBeNull()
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

  it("asks before Viewer, saying which keys stop working", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner")
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Wei")
    await pickOption(user, "Workspace role for Wei", "Viewer", table)
    const confirm = await screen.findByRole("alertdialog")
    expect(confirm).toHaveTextContent("Make Wei a viewer of Platform?")
    expect(confirm).toHaveTextContent(
      /cannot create API keys here\. The API keys they created in Platform stop working/,
    )
    await user.click(within(confirm).getByRole("button", { name: "Cancel" }))
    expect(writes(calls)).toEqual([])
    expect(selectTrigger("Workspace role for Wei", table)).toHaveTextContent(
      "Member",
    )
  })

  it("asks before making someone an admin of the workspace", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner")
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Wei")
    await pickOption(user, "Workspace role for Wei", "Admin", table)
    const confirm = await screen.findByRole("alertdialog")
    expect(confirm).toHaveTextContent("Make Wei an admin of Platform?")
    expect(confirm).toHaveTextContent(/add and remove people here/)
    await user.click(
      within(confirm).getByRole("button", { name: "Make admin" }),
    )
    await waitFor(() =>
      expect(writes(calls)).toEqual([
        expect.objectContaining({
          method: "PATCH",
          path: "/workspaces/ws-platform/members/login-Wei",
          search: "?role=admin",
        }),
      ]),
    )
    await waitFor(() =>
      expect(selectTrigger("Workspace role for Wei", table)).toHaveTextContent(
        "Admin",
      ),
    )
  })

  it("lists an organization admin who was not added to the workspace, with nothing to change or remove", async () => {
    await renderPeople("owner", "ws-platform", {
      members: [
        person("Ada", [], { role: "admin" }),
        person("Olu", [["ws-platform", "member"]], { role: "owner" }),
      ],
    })
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Ada")
    expect(within(table).getByText("Organization admin")).toBeVisible()
    expect(within(table).getByText("Organization owner")).toBeVisible()
    // Olu was added by name, so only Ada is here through the role alone.
    expect(
      within(within(table).getAllByRole("row")[1]).getByText(
        "Via organization role",
      ),
    ).toBeVisible()
    expect(within(table).getAllByText("Via organization role")).toHaveLength(1)
    expect(
      within(table).queryByRole("button", { name: /^Workspace role for/ }),
    ).toBeNull()
    expect(
      within(table).queryByRole("button", { name: /^Actions for/ }),
    ).toBeNull()
  })

  it("holds back an organization admin's address as already in the workspace", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      members: [person("Ada", [], { role: "admin" })],
    })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "ada@mozilla.ai")

    expect(
      within(dialog).getByRole("list", { name: "Before you add" }),
    ).toHaveTextContent(
      "Already in this workspace: an organization admin is a member of every one.",
    )
  })

  it("says why no workspace limit reaches an organization admin who was not added", async () => {
    await renderPeople("owner", "ws-platform", {
      personId: "om-Ada",
      members: [person("Ada", [], { role: "admin" })],
    })

    expect(
      await screen.findByText(/^No personal limit: organization admin\./),
    ).toHaveTextContent(
      "A limit for each person added to Platform does not apply to them.",
    )
    expect(screen.getByText(/Every workspace/)).toBeVisible()
    expect(screen.getByText("Via organization role in Platform")).toBeVisible()
  })

  it("does not mark an organization owner who was added to the workspace", async () => {
    await renderPeople("owner", "ws-platform", {
      personId: "om-Olu",
      members: [person("Olu", [["ws-platform", "member"]], { role: "owner" })],
    })
    expect(await screen.findByText(/Organization owner/)).toBeVisible()
    expect(screen.queryByText(/Via organization role/)).toBeNull()
  })

  it("lists the workspace's invitations under Invited, with a count beside the people", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "admin" }],
        }),
        organizationInvitation({
          id: "inv-mo",
          email: "mo@example.com",
          workspaces: [{ workspace_id: "ws-mobile", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    const invited = await screen.findByRole("button", { name: "Invited 1" })
    expect(screen.getByRole("button", { name: "Members 1" })).toBeVisible()
    // An invitee is not a person yet, so they are not a row among the people.
    expect(screen.queryByText("li@example.com")).toBeNull()

    await user.click(invited)
    const table = await screen.findByRole("grid", { name: "Invitations" })
    const row = (await within(table).findByText("li@example.com")).closest(
      "[role=row]",
    ) as HTMLElement
    expect(within(row).getByText("Admin")).toBeVisible()
    expect(within(table).queryByText("mo@example.com")).toBeNull()
    expect(
      within(table).getByRole("button", {
        name: /^Actions for li@example.com/,
      }),
    ).toBeVisible()
    expect(
      calls.some(
        (call) =>
          call.path === "/organizations/me/member-invitations" &&
          new URLSearchParams(call.search).get("workspace_id") ===
            "ws-platform",
      ),
    ).toBe(true)
  })

  it("lets an organization owner cancel an expired invitation from Invited", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          state: "expired",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await user.click(await screen.findByRole("button", { name: "Invited 1" }))
    const table = await screen.findByRole("grid", { name: "Invitations" })
    expect(await within(table).findByText("EXPIRED")).toBeVisible()
    await user.click(
      within(table).getByRole("button", {
        name: /^Actions for li@example.com/,
      }),
    )
    await user.click(
      await screen.findByRole("menuitem", { name: /Cancel invitation/ }),
    )
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Cancel invitation",
      }),
    )
    await waitFor(() =>
      expect(writes(calls)).toContainEqual(
        expect.objectContaining({
          method: "DELETE",
          path: "/organizations/me/member-invitations/inv-li",
        }),
      ),
    )
  })

  it("shows a workspace admin the invitations to their workspace, read only", async () => {
    const user = userEvent.setup()
    await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await user.click(await screen.findByRole("button", { name: "Invited 1" }))
    const table = await screen.findByRole("grid", { name: "Invitations" })
    expect(await within(table).findByText("li@example.com")).toBeVisible()
    expect(
      within(table).queryByRole("button", { name: /^Actions for/ }),
    ).toBeNull()
    expect(
      screen.getByText(
        /An organization owner or admin can send one again or cancel it\./,
      ),
    ).toBeVisible()
  })

  it("shows no Invited view to someone who does not manage the workspace", async () => {
    await renderPeople("member", "ws-platform")
    await screen.findByRole("grid", { name: "People" })
    expect(screen.queryByRole("button", { name: /^Invited/ })).toBeNull()
  })

  it("refuses an address pasted alone but not yet added, and sends it once it is", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner")
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    const field = within(dialog).getByRole("combobox", { name: "People" })
    await user.click(field)
    await user.paste("new@example.com")
    // Still "Add": the address is in the field, not yet a chip.
    await user.click(within(dialog).getByRole("button", { name: "Add" }))
    expect(
      await within(dialog).findByText(
        "“new@example.com” is not added yet. Press Enter to add it, or clear it.",
      ),
    ).toBeVisible()
    expect(writes(calls)).toEqual([])

    await user.click(field)
    await user.keyboard("{Enter}")
    await user.click(within(dialog).getByRole("button", { name: /^Invite/ }))
    await screen.findByRole("dialog", { name: /Platform/ })
    expect(writes(calls)).toEqual([
      expect.objectContaining({
        method: "POST",
        path: "/organizations/me/member-invitations/bulk",
        body: expect.objectContaining({ emails: ["new@example.com"] }),
      }),
    ])
  })

  it("takes addresses out of a mail client's recipients, and refuses a bad one left over", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner")
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    const field = within(dialog).getByRole("combobox", { name: "People" })
    await user.click(field)
    await user.paste("Jane Doe <jane@example.com>")
    expect(
      within(dialog).getByRole("list", { name: "People, selected" }),
    ).toHaveTextContent("jane@example.com· To be invited")
    await user.paste("a@example.com, bob@acme, hana@mozilla.ai")
    expect(
      within(
        within(dialog).getByRole("list", { name: "People, selected" }),
      ).getAllByRole("listitem"),
    ).toHaveLength(3)
    expect(field).toHaveValue("bob@acme")
    await user.click(
      within(dialog).getByRole("button", { name: /^Add|^Invite/ }),
    )
    expect(
      await within(dialog).findByText(
        "“bob@acme” is not an email address. Correct it or clear it.",
      ),
    ).toBeVisible()
    expect(writes(calls)).toEqual([])
  })

  it("refuses to submit an organization member's address typed but not picked", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      members: [
        person("Wei", [["ws-platform", "member"]]),
        person("Toto", [["ws-mobile", "member"]]),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    const field = within(dialog).getByRole("combobox", { name: "People" })
    await user.click(field)
    await user.type(field, "toto@mozilla.ai")
    await user.click(within(dialog).getByRole("button", { name: "Add" }))

    expect(
      await within(dialog).findByText(
        "“toto@mozilla.ai” is not added yet. Press Enter to add it, or clear it.",
      ),
    ).toBeVisible()
    expect(writes(calls)).toEqual([])
  })

  it("says an address is already invited here before anything is sent, and offers its actions", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          role: "member",
          workspaces: [{ workspace_id: "ws-platform", role: "admin" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "li@example.com")

    expect(
      await within(dialog).findByText(
        /Already invited, as a Member of the organization, with Platform as an Admin\./,
      ),
    ).toBeVisible()
    expect(
      within(dialog).getByRole("list", { name: "People, selected" }),
    ).toHaveTextContent("li@example.com· Already invited")
    expect(
      within(dialog).getByRole("button", {
        name: "Send again for li@example.com",
      }),
    ).toBeVisible()
    await user.click(
      within(dialog).getByRole("button", {
        name: "Cancel invitation for li@example.com",
      }),
    )
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Cancel invitation",
      }),
    )
    await waitFor(() =>
      expect(writes(calls)).toEqual([
        expect.objectContaining({
          method: "DELETE",
          path: "/organizations/me/member-invitations/inv-li",
        }),
      ]),
    )
  })

  it("does not submit Add people when the link from Send again is acknowledged", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      mail: "none" as MailReadiness,
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "li@example.com")
    await addEntry(user, dialog, "bob@example.com")
    await user.click(
      await within(dialog).findByRole("button", {
        name: "Send again for li@example.com",
      }),
    )
    const link = await screen.findByRole("dialog", {
      name: "Share the new link",
    })
    await user.click(within(link).getByRole("button", { name: "Done" }))
    await waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: "Share the new link" }),
      ).toBeNull(),
    )

    expect(
      screen.getByRole("dialog", { name: "Add people to Platform" }),
    ).toBeVisible()
    expect(writes(calls).filter((call) => call.path.endsWith("/bulk"))).toEqual(
      [],
    )
  })

  it("says at once that more addresses than one request takes cannot be checked", async () => {
    const user = userEvent.setup()
    await renderPeople("owner")
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await user.click(within(dialog).getByRole("combobox", { name: "People" }))
    await user.paste(
      Array.from({ length: 101 }, (_, at) => `p${at}@example.com`).join(", "),
    )
    expect(
      await within(dialog).findByText("Enter at most 100 addresses at once."),
    ).toBeVisible()
  })

  it("names the workspace an address is invited to instead, to an owner who was not added to it", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      isInMobile: false,
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-mobile", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "li@example.com")

    expect(
      await within(dialog).findByText(
        /Already invited, as a Member of the organization, with Mobile as a Member\. Add them here once they accept/,
      ),
    ).toBeVisible()
    expect(
      within(dialog).getByRole("list", { name: "People, selected" }),
    ).toHaveTextContent("li@example.com· Invited elsewhere")
  })

  it("states an expired admin invitation's role before replacing it with a member one", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      invitations: [
        organizationInvitation({
          id: "inv-kim",
          email: "kim@example.com",
          role: "admin",
          state: "expired",
          workspaces: [{ workspace_id: "ws-mobile", role: "admin" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "kim@example.com")

    expect(
      await within(dialog).findByText(
        /Their invitation expired\. It offered an Admin of the organization, which is in every workspace\. Inviting them replaces it with a Member of the organization, with Platform as a Member only\./,
      ),
    ).toBeVisible()
    expect(
      within(dialog).getByRole("list", { name: "People, selected" }),
    ).toHaveTextContent("kim@example.com· Invitation expired")

    await user.click(within(dialog).getByRole("button", { name: "Invite" }))
    expect(
      await screen.findByText(
        /Their expired invitation offered an Admin of the organization, which is in every workspace\. This one offers a Member of the organization, with Platform as a Member only\./,
      ),
    ).toBeVisible()
    expect(writes(calls)).toEqual([
      expect.objectContaining({
        path: "/organizations/me/member-invitations/bulk",
        body: expect.objectContaining({
          emails: ["kim@example.com"],
          role: "member",
        }),
      }),
    ])
  })

  it("tells a workspace admin who can act on an invitation already here", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "li@example.com")

    expect(
      await within(dialog).findByText(
        /Already invited, as a Member of the organization, with Platform as a Member\. An organization owner or admin can send it again or cancel it\./,
      ),
    ).toBeVisible()
    expect(
      within(dialog).queryByRole("button", { name: /^Send again/ }),
    ).toBeNull()
    const lookups = calls.filter(
      (call) =>
        call.path === "/organizations/me/member-invitations" &&
        new URLSearchParams(call.search).has("email"),
    )
    expect(lookups.length).toBeGreaterThan(0)
    for (const call of lookups) {
      expect(new URLSearchParams(call.search).get("workspace_id")).toBe(
        "ws-platform",
      )
    }
  })

  it("offers the invitation's actions where the server refused an address invited meanwhile", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      invitedMeanwhile: ["lee@example.com"],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "lee@example.com")
    await waitFor(() =>
      expect(
        within(dialog).getByRole("list", { name: "People, selected" }),
      ).toHaveTextContent("lee@example.com· To be invited"),
    )
    await user.click(within(dialog).getByRole("button", { name: "Invite" }))

    const result = await screen.findByRole("dialog", {
      name: "0 of 1 added to Platform",
    })
    expect(within(result).getByText(/already has an invitation/)).toBeVisible()
    expect(
      await within(result).findByRole("button", {
        name: "Cancel invitation for lee@example.com",
      }),
    ).toBeVisible()
  })

  it.each([
    ["fails", "says why Send again failed on the result"],
    ["hangs", "stays open while Send again from the result is on its way"],
  ] as const)("%s: %s", async (resend, _title) => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      mail: "none" as MailReadiness,
      invitedMeanwhile: ["lee@example.com"],
      resend,
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "lee@example.com")
    await waitFor(() =>
      expect(
        within(dialog).getByRole("list", { name: "People, selected" }),
      ).toHaveTextContent("lee@example.com· To be invited"),
    )
    await user.click(within(dialog).getByRole("button", { name: "Invite" }))
    const result = await screen.findByRole("dialog", {
      name: "0 of 1 added to Platform",
    })
    await user.click(
      await within(result).findByRole("button", {
        name: "Send again for lee@example.com",
      }),
    )

    if (resend === "fails") {
      expect(
        await within(result).findByText(
          "lee@example.com was not sent again. This invitation cannot be sent again yet.",
        ),
      ).toBeVisible()
      return
    }
    await user.click(within(result).getByRole("button", { name: "Done" }))
    expect(
      screen.getByRole("dialog", { name: "0 of 1 added to Platform" }),
    ).toBeVisible()
  })

  it("locks the addresses while Invite is on its way", async () => {
    const user = userEvent.setup()
    const mock = await renderPeople("owner", "ws-platform", {
      invitedMeanwhile: ["lee@example.com"],
      isInviteHeld: true,
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "lee@example.com")
    await waitFor(() =>
      expect(
        within(dialog).getByRole("list", { name: "People, selected" }),
      ).toHaveTextContent("lee@example.com· To be invited"),
    )
    await user.click(within(dialog).getByRole("button", { name: "Invite" }))
    expect(
      within(dialog).getByRole("button", { name: "Remove lee@example.com" }),
    ).toBeDisabled()

    await act(async () => mock.releaseInvite())
    const result = await screen.findByRole("dialog", {
      name: "0 of 1 added to Platform",
    })
    expect(
      await within(result).findByRole("button", {
        name: "Cancel invitation for lee@example.com",
      }),
    ).toBeVisible()
  })

  it("shows the link from a Send again pressed under Invited after the view changed", async () => {
    const user = userEvent.setup()
    const mock = await renderPeople("owner", "ws-platform", {
      mail: "none" as MailReadiness,
      resend: "held",
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Invited 1" }))
    const table = await screen.findByRole("grid", { name: "Invitations" })
    await user.click(
      await within(table).findByRole("button", {
        name: /^Actions for li@example.com/,
      }),
    )
    await user.click(
      await screen.findByRole("menuitem", { name: /Send again/ }),
    )
    await user.click(screen.getByRole("button", { name: /^Members/ }))
    await screen.findByRole("grid", { name: "People" })

    await act(async () => mock.releaseResend())
    expect(
      await screen.findByRole("dialog", { name: "Share the new link" }),
    ).toHaveTextContent("/accept-invitation#token=0")
  })

  it("keeps a cancel's confirmation open until it answers, and shows its failure there", async () => {
    const user = userEvent.setup()
    const mock = await renderPeople("owner", "ws-platform", {
      cancel: "held-fails",
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Invited 1" }))
    const table = await screen.findByRole("grid", { name: "Invitations" })
    await user.click(
      await within(table).findByRole("button", {
        name: /^Actions for li@example.com/,
      }),
    )
    await user.click(
      await screen.findByRole("menuitem", { name: /Cancel invitation/ }),
    )
    const confirm = await screen.findByRole("alertdialog", {
      name: "Cancel this invitation?",
    })
    await user.click(
      within(confirm).getByRole("button", { name: "Cancel invitation" }),
    )
    await user.keyboard("{Escape}")
    expect(confirm).toBeVisible()

    await act(async () => mock.releaseCancel())
    expect(
      await within(confirm).findByText("This invitation was already answered."),
    ).toBeVisible()
  })

  it("locks the addresses while a Send again is on its way, then shows its link", async () => {
    const user = userEvent.setup()
    const mock = await renderPeople("owner", "ws-platform", {
      mail: "none" as MailReadiness,
      resend: "held",
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    await addEntry(user, dialog, "li@example.com")
    await user.click(
      await within(dialog).findByRole("button", {
        name: "Send again for li@example.com",
      }),
    )

    expect(
      within(dialog).getByRole("button", { name: "Remove li@example.com" }),
    ).toBeDisabled()
    expect(
      within(dialog).getByRole("combobox", { name: "People" }),
    ).toBeDisabled()
    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("dialog", { name: "Add people to Platform" }),
    ).toBeVisible()
    expect(
      within(dialog).getByRole("button", { name: "Cancel" }),
    ).toBeDisabled()

    await act(async () => mock.releaseResend())
    expect(
      await screen.findByRole("dialog", { name: "Share the new link" }),
    ).toHaveTextContent("/accept-invitation#token=0")
  })

  it("forgets a failed Send again once the addresses change, and on a new submit", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      mail: "none" as MailReadiness,
      resend: "fails",
      invitations: [
        organizationInvitation({
          id: "inv-li",
          email: "li@example.com",
          workspaces: [{ workspace_id: "ws-platform", role: "member" }],
        }),
      ],
    })
    await screen.findByRole("grid", { name: "People" })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog", {
      name: "Add people to Platform",
    })
    const failure =
      "li@example.com was not sent again. This invitation cannot be sent again yet."
    await addEntry(user, dialog, "li@example.com")
    await user.click(
      await within(dialog).findByRole("button", {
        name: "Send again for li@example.com",
      }),
    )
    expect(await within(dialog).findByText(failure)).toBeVisible()

    await addEntry(user, dialog, "bob@example.com")
    expect(within(dialog).queryByText(failure)).toBeNull()
    await waitFor(() =>
      expect(
        within(dialog).getByRole("list", { name: "People, selected" }),
      ).toHaveTextContent("bob@example.com· To be invited"),
    )

    await user.click(
      await within(dialog).findByRole("button", {
        name: "Send again for li@example.com",
      }),
    )
    expect(await within(dialog).findByText(failure)).toBeVisible()
    await user.click(within(dialog).getByRole("button", { name: /^Invite/ }))
    const result = await screen.findByRole("dialog", {
      name: "Added to Platform",
    })
    expect(within(result).queryByText(failure)).toBeNull()
  })

  it("opens a person's sessions in their workspace, for an owner who was not added to it", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      isInMobile: false,
      personId: "om-Hana",
    })

    await user.click(await screen.findByRole("link", { name: "All sessions" }))

    await waitFor(() =>
      expect(
        window.localStorage.getItem("otari.dashboard.selectedWorkspace"),
      ).toBe("ws-mobile"),
    )
  })

  it("opens an organization admin's sessions where they ran, not where they are only a member", async () => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      personId: "om-Ada",
      members: [person("Ada", [], { role: "admin" })],
      sessions: [
        traceSummary({ user_id: "user-Ada", workspace_id: "ws-mobile" }),
      ],
    })

    await screen.findByRole("grid", { name: /essions/ })
    await user.click(await screen.findByRole("link", { name: "All sessions" }))

    await waitFor(() =>
      expect(
        window.localStorage.getItem("otari.dashboard.selectedWorkspace"),
      ).toBe("ws-mobile"),
    )
  })

  it.each([
    ["keeps the workspace an admin was added to", true, "ws-platform"],
    [
      "leaves it once every session is known to be elsewhere",
      false,
      "ws-mobile",
    ],
  ])("%s", async (_case, hasMoreSessions, expected) => {
    const user = userEvent.setup()
    await renderPeople("owner", "ws-platform", {
      personId: "om-Ada",
      members: [person("Ada", [["ws-platform", "member"]], { role: "admin" })],
      sessions: [
        traceSummary({
          name: "Fix the parser",
          user_id: "user-Ada",
          workspace_id: "ws-mobile",
        }),
      ],
      hasMoreSessions,
    })
    await screen.findByText("Fix the parser")
    await user.click(await screen.findByRole("link", { name: "All sessions" }))
    await waitFor(() =>
      expect(
        window.localStorage.getItem("otari.dashboard.selectedWorkspace"),
      ).toBe(expected),
    )
  })

  it.each(["hangs", "fails"] as const)(
    "opens an organization admin's sessions where they were added, when reading them %s",
    async (sessionsRead) => {
      const user = userEvent.setup()
      await renderPeople("owner", "ws-platform", {
        personId: "om-Ada",
        members: [person("Ada", [["ws-mobile", "member"]], { role: "admin" })],
        sessionsRead,
      })
      if (sessionsRead === "fails") {
        await screen.findAllByText("Traces are down", {}, { timeout: 10_000 })
      }

      await user.click(
        await screen.findByRole("link", { name: "All sessions" }),
      )

      await waitFor(() =>
        expect(
          window.localStorage.getItem("otari.dashboard.selectedWorkspace"),
        ).toBe("ws-mobile"),
      )
    },
    15_000,
  )

  it("shows an organization admin's own limit beside the workspace's that does not reach them", async () => {
    await renderPeople("owner", "ws-platform", {
      personId: "om-Ada",
      members: [person("Ada", [], { role: "admin" })],
      ceilings: [
        organizationSpendCeiling({
          scope_type: "org_member",
          scope_id: "om-Ada",
          name: "Ada, monthly",
          max_budget: 40,
          current_spend: 0,
        }),
      ],
    })

    expect(await screen.findByText(/Ada, monthly/)).toBeVisible()
    expect(
      screen.getByText(
        "A limit for each person added to Platform does not apply to them: organization admin.",
      ),
    ).toBeVisible()
    expect(screen.queryByText(/No personal limit/)).toBeNull()
  })

  it("does not say an organization admin with a token limit has no limit", async () => {
    await renderPeople("owner", "ws-platform", {
      personId: "om-Ada",
      members: [person("Ada", [], { role: "admin" })],
      ceilings: [
        organizationSpendCeiling({
          scope_type: "org_member",
          scope_id: "om-Ada",
          max_budget: null,
          token_limit: 1000,
        }),
      ],
    })

    expect(
      await screen.findByText(
        /A limit for each person added to Platform does not/,
      ),
    ).toBeVisible()
    expect(screen.queryByText(/No personal limit/)).toBeNull()
  })

  it("says an organization admin whose only budget caps nothing has no limit", async () => {
    await renderPeople("owner", "ws-platform", {
      personId: "om-Ada",
      members: [person("Ada", [], { role: "admin" })],
      ceilings: [
        organizationSpendCeiling({
          scope_type: "org_member",
          scope_id: "om-Ada",
          max_budget: null,
        }),
      ],
    })

    expect(
      await screen.findByText(/^No personal limit: organization admin\./),
    ).toBeVisible()
  })

  it("tells a teammate that no workspace limit reaches an organization admin", async () => {
    await renderPeople("member", "ws-platform", {
      personId: "om-Ada",
      members: [person("Ada", [], { role: "admin" })],
    })

    expect(
      await screen.findByText(
        "A limit for each person added to Platform does not apply to them: organization admin.",
      ),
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
    await addEntry(user, dialog, "toto@mozilla.ai")
    // Matched to the member, and marked as already in the organization.
    expect(
      within(dialog).getByRole("list", { name: "People, selected" }),
    ).toHaveTextContent("Toto· In the organization")
    await pickOption(user, "Workspace role", /^Admin/, dialog)
    // Nobody to invite, so no notice and a plain "Add".
    expect(within(dialog).queryByText(/is not in .* yet/)).toBeNull()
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
    await within(table).findByText("Toto")
    await waitFor(() =>
      expect(selectTrigger("Workspace role for Toto", table)).toHaveTextContent(
        "Admin",
      ),
    )
  })

  it("invites a new address into the workspace, as a member of the organization", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("admin", "ws-platform", {
      workspaceRole: "owner",
      members: [
        person("Wei", [["ws-platform", "member"]]),
        person("Toto", [["ws-mobile", "member"]]),
      ],
    })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog")
    const field = within(dialog).getByRole("combobox", { name: "People" })
    await user.click(field)
    // Several at once, mixed: a stranger, someone already here, a member.
    await user.paste("new@example.com, wei@mozilla.ai\ntoto@mozilla.ai")
    const chips = within(dialog).getByRole("list", { name: "People, selected" })
    expect(chips).toHaveTextContent("new@example.com· To be invited")
    expect(chips).toHaveTextContent("wei@mozilla.ai· Already here")
    expect(chips).toHaveTextContent("Toto· In the organization")
    expect(
      within(dialog).getByRole("list", { name: "Before you add" }),
    ).toHaveTextContent("wei@mozilla.ai: Already in this workspace.")
    expect(
      await within(dialog).findByText(
        "new@example.com is not in Default Organization yet. They will be invited to the organization as a Member, with access to Platform only. They get an email to accept.",
      ),
    ).toBeVisible()
    await pickOption(user, "Workspace role", /^Admin/, dialog)
    await user.click(
      within(dialog).getByRole("button", { name: "Add and invite" }),
    )

    const result = await screen.findByRole("dialog", {
      name: "Added to Platform",
    })
    expect(within(result).getByText("Invited")).toBeVisible()
    expect(within(result).getByText("Already here")).toBeVisible()
    expect(writes(calls)).toEqual(
      expect.arrayContaining([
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
        expect.objectContaining({
          method: "POST",
          path: "/workspaces/ws-platform/members/login-Toto",
        }),
      ]),
    )
  })

  it("says Viewers are invited as Viewers, and links on a deployment without mail", async () => {
    const user = userEvent.setup()
    await renderPeople("admin", "ws-platform", {
      workspaceRole: "owner",
      mail: "none" as MailReadiness,
    })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog")
    await within(dialog).getByRole("combobox", { name: "People" }).focus()
    await user.paste("a@example.com b@example.com")
    await pickOption(user, "Workspace role", /^Viewer/, dialog)
    expect(
      within(dialog).getByText(
        "2 people are not in Default Organization yet. They will be invited to the organization as Viewers, with access to Platform only. Nobody is emailed here, so you get a link to share with each of them.",
      ),
    ).toBeVisible()
    expect(
      within(dialog).getByRole("button", { name: "Invite 2 people" }),
    ).toBeVisible()
    // A chip comes off from the keyboard too.
    await user.click(
      within(dialog).getByRole("button", { name: "Remove a@example.com" }),
    )
    expect(within(dialog).getByRole("button", { name: "Invite" })).toBeVisible()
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
    await addEntry(user, dialog, "toto@mozilla.ai")
    await pickOption(user, "Workspace role", /^Admin/, dialog)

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
      within(fresh).queryByRole("list", { name: "People, selected" }),
    ).toBeNull()
  })

  it("tells a workspace admin that an organization manager has to invite someone new", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("member", "ws-platform", {
      workspaceRole: "admin",
    })
    await user.click(await screen.findByRole("button", { name: "Add people" }))
    const dialog = await screen.findByRole("dialog")
    await addEntry(user, dialog, "new@example.com")
    // Said on the chip before anything is sent.
    await waitFor(() =>
      expect(
        within(dialog).getByRole("list", { name: "Before you add" }),
      ).toHaveTextContent(/An organization owner or admin has to invite them/),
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

  it("applies Member at once, and shows a refusal with the role unchanged", async () => {
    const user = userEvent.setup()
    const { calls } = await renderPeople("owner", "ws-platform", {
      members: [person("Ana", [["ws-platform", "admin"]])],
      roleChangeFails: true,
    })
    const table = await screen.findByRole("grid", { name: "People" })
    await within(table).findByText("Ana")
    expect(
      within(table).queryByRole("menuitem", { name: /Change workspace role/ }),
    ).toBeNull()
    await pickOption(user, "Workspace role for Ana", "Member", table)
    expect(screen.queryByRole("alertdialog")).toBeNull()
    expect(await within(table).findByRole("alert")).toHaveTextContent(
      "Not allowed",
    )
    expect(writes(calls)).toEqual([
      expect.objectContaining({ method: "PATCH", search: "?role=member" }),
    ])
    expect(selectTrigger("Workspace role for Ana", table)).toHaveTextContent(
      "Admin",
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

  it("explains why a member sees only their own usage", async () => {
    await renderPeople("member")
    const table = await screen.findByRole("grid", { name: "People" })
    expect(await within(table).findByText("Wei")).toBeVisible()
    expect(
      within(table).getByRole("columnheader", { name: "Sessions" }),
    ).toBeVisible()
    expect(
      screen.getByText(/You see only your own usage in this workspace/),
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
