import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  MembershipRole,
  OrganizationInvitation,
  Workspace,
} from "@/client"
import { OrganizationInvitationsTable } from "@/features/organization/OrganizationInvitationsTable"
import { useInvitationActions } from "@/features/organization/useInvitationActions"
import { API_ROOT } from "@/shared/api/client"
import { ToastProvider } from "@/shared/hooks/useToast"
import {
  organization,
  organizationContext,
  organizationInvitation,
  workspace,
} from "@/tests/fixtures"
import { getRowMenuItem, pressRowAction } from "@/tests/rowMenu"

interface Request {
  url: string
  method: string
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}

function mockApi(opts: {
  invitations?: OrganizationInvitation[]
  workspaces?: Workspace[]
  resendResult?: unknown
  /** Holds the resend until the returned function is called. */
  isResendHeld?: boolean
  callerRole?: MembershipRole
}) {
  let release = () => {}
  let organizationId = organization().id
  const invitations = opts.invitations ?? []
  const requests: Request[] = []
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? "GET"
      requests.push({ url, method })
      const path = url.replace(API_ROOT, "")
      if (path === "/organizations/me") {
        return jsonResponse(
          organizationContext({
            role: opts.callerRole ?? "owner",
            organization: organization({ id: organizationId }),
          }),
        )
      }
      if (path.startsWith("/workspaces")) {
        return jsonResponse({ data: opts.workspaces ?? [], count: 0 })
      }
      if (path.includes("/member-invitations/") && method === "POST") {
        if (!opts.isResendHeld) return jsonResponse(opts.resendResult ?? {})
        return new Promise<Response>((resolve) => {
          release = () => resolve(jsonResponse(opts.resendResult ?? {}))
        })
      }
      if (path.includes("/member-invitations/") && method === "DELETE") {
        return new Response(null, { status: 204 })
      }
      if (path.startsWith("/organizations/me/member-invitations")) {
        return jsonResponse({ data: invitations, count: invitations.length })
      }
      return jsonResponse({})
    }),
  )
  return Object.assign(requests, {
    release: () => release(),
    switchOrganization: (id: string) => {
      organizationId = id
    },
  })
}

// The page owns the actions and renders their dialogs beside the table.
function WithActions(props: { workspaceId?: string; canAct?: boolean }) {
  const actions = useInvitationActions()
  return (
    <>
      <OrganizationInvitationsTable actions={actions} {...props} />
      {actions.dialogs}
    </>
  )
}

function renderTable(
  props: { workspaceId?: string; canAct?: boolean } = {},
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } }),
) {
  return render(
    <QueryClientProvider client={client}>
      <ToastProvider>
        <WithActions {...props} />
      </ToastProvider>
    </QueryClientProvider>,
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe("OrganizationInvitationsTable", () => {
  it("names the address, the role and the workspaces the invitation offers", async () => {
    mockApi({
      invitations: [
        organizationInvitation({
          email: "ada@example.com",
          role: "admin",
          workspaces: [{ workspace_id: "ws-1", role: "member" }],
        }),
      ],
      workspaces: [workspace({ id: "ws-1", name: "Platform" })],
    })

    renderTable()

    expect(await screen.findByText("ada@example.com")).toBeInTheDocument()
    expect(await screen.findByText("Platform")).toBeInTheDocument()
    expect(screen.getByText("INVITED")).toBeInTheDocument()
  })

  it("marks an invitation past its deadline as expired", async () => {
    mockApi({
      invitations: [
        organizationInvitation({ email: "ada@example.com", state: "expired" }),
      ],
    })

    renderTable()

    expect(await screen.findByText("EXPIRED")).toBeInTheDocument()
  })

  it("says why a resend is unavailable to this caller", async () => {
    const actor = userEvent.setup()
    mockApi({
      invitations: [
        organizationInvitation({
          email: "ada@example.com",
          resend: { available_at: null, refusal: "owner_role" },
        }),
      ],
    })

    renderTable()
    await screen.findByText("ada@example.com")

    const action = await getRowMenuItem(actor, /^Send again/)
    expect(action).toHaveAttribute("aria-disabled", "true")
    expect(
      screen.getByText("An owner invitation is an owner's to send again."),
    ).toBeInTheDocument()

    // The menu is left open by the helper, and an open popover hides the page.
    await actor.keyboard("{Escape}")
  })

  it("names when a resend sent a moment ago becomes available", async () => {
    const actor = userEvent.setup()
    mockApi({
      invitations: [
        organizationInvitation({
          email: "ada@example.com",
          resend: {
            available_at: "2026-02-01T10:00:00Z",
            refusal: "too_soon",
          },
        }),
      ],
    })

    renderTable()
    await screen.findByText("ada@example.com")
    await getRowMenuItem(actor, /^Send again/)

    expect(screen.getByText(/You can send it again from/)).toBeInTheDocument()

    await actor.keyboard("{Escape}")
  })

  it("hands over the new link when a resend comes back with one", async () => {
    const actor = userEvent.setup()
    mockApi({
      invitations: [
        organizationInvitation({ id: "inv-1", email: "ada@example.com" }),
      ],
      resendResult: {
        email: "ada@example.com",
        accept_link: "https://otari.example/accept?token=abc123",
        invitation: organizationInvitation({
          id: "inv-1",
          email: "ada@example.com",
        }),
      },
    })

    renderTable()
    await screen.findByText("ada@example.com")
    await pressRowAction(actor, /^Send again/)

    expect(
      await screen.findByText("https://otari.example/accept?token=abc123"),
    ).toBeInTheDocument()
  })

  it("drops a resend's link that lands after switching organization", async () => {
    const actor = userEvent.setup()
    const api = mockApi({
      isResendHeld: true,
      invitations: [
        organizationInvitation({ id: "inv-1", email: "ada@example.com" }),
      ],
      resendResult: {
        email: "ada@example.com",
        accept_link: "https://otari.example/accept?token=abc123",
        invitation: organizationInvitation({
          id: "inv-1",
          email: "ada@example.com",
        }),
      },
    })
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    renderTable({}, client)
    await screen.findByText("ada@example.com")
    await pressRowAction(actor, /^Send again/)

    api.switchOrganization("org-elsewhere")
    await act(() => client.invalidateQueries())
    await act(async () => api.release())
    await waitFor(() =>
      expect(api.filter((one) => one.method === "POST")).toHaveLength(1),
    )
    expect(
      screen.queryByText("https://otari.example/accept?token=abc123"),
    ).toBeNull()
  })

  it("says nothing of a delivered resend that lands after switching organization", async () => {
    const actor = userEvent.setup()
    const api = mockApi({
      isResendHeld: true,
      invitations: [
        organizationInvitation({ id: "inv-1", email: "ada@example.com" }),
      ],
      resendResult: {
        email: "ada@example.com",
        accept_link: null,
        invitation: organizationInvitation({
          id: "inv-1",
          email: "ada@example.com",
        }),
      },
    })
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    })
    renderTable({}, client)
    await screen.findByText("ada@example.com")
    await pressRowAction(actor, /^Send again/)

    api.switchOrganization("org-elsewhere")
    await act(() => client.invalidateQueries())
    await act(async () => api.release())
    await waitFor(() =>
      expect(api.filter((one) => one.method === "POST")).toHaveLength(1),
    )
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)))
    expect(screen.queryByText("Invitation sent again")).toBeNull()
  })

  it("confirms a resend the deployment delivered, where no link comes back", async () => {
    const actor = userEvent.setup()
    mockApi({
      invitations: [
        organizationInvitation({ id: "inv-1", email: "ada@example.com" }),
      ],
      resendResult: {
        email: "ada@example.com",
        accept_link: null,
        invitation: organizationInvitation({
          id: "inv-1",
          email: "ada@example.com",
        }),
      },
    })

    renderTable()
    await screen.findByText("ada@example.com")
    await pressRowAction(actor, /^Send again/)

    expect(await screen.findByText("Invitation sent again")).toBeInTheDocument()
  })

  it("still offers both actions on an invitation that expired", async () => {
    const actor = userEvent.setup()
    mockApi({
      invitations: [
        organizationInvitation({ email: "ada@example.com", state: "expired" }),
      ],
    })

    renderTable()
    await screen.findByText("ada@example.com")

    await getRowMenuItem(actor, /^Send again/)
    const menu = screen.getByRole("menu")
    for (const name of [/^Send again/, /^Cancel invitation/]) {
      expect(within(menu).getByRole("menuitem", { name })).not.toHaveAttribute(
        "aria-disabled",
        "true",
      )
    }

    await actor.keyboard("{Escape}")
  })

  it("steps back a page when the last invitation on it is canceled", async () => {
    const actor = userEvent.setup()
    const held = Array.from({ length: 26 }, (_, at) =>
      organizationInvitation({
        id: `inv-${at}`,
        email: `member-${at}@example.com`,
      }),
    )
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)
        const method = init?.method ?? "GET"
        const path = url.replace(API_ROOT, "")
        if (path === "/organizations/me") {
          return jsonResponse(organizationContext({ role: "owner" }))
        }
        if (path.startsWith("/workspaces")) {
          return jsonResponse({ data: [], count: 0 })
        }
        if (path.includes("/member-invitations/") && method === "DELETE") {
          const id = path.split("/member-invitations/")[1]
          held.splice(
            held.findIndex((one) => one.id === id),
            1,
          )
          return new Response(null, { status: 204 })
        }
        if (path.startsWith("/organizations/me/member-invitations")) {
          const asked = new URL(url, "http://localhost").searchParams
          const skip = Number(asked.get("skip") ?? 0)
          const limit = Number(asked.get("limit") ?? 25)
          return jsonResponse({
            data: held.slice(skip, skip + limit),
            count: held.length,
          })
        }
        return jsonResponse({})
      }),
    )

    renderTable()
    await screen.findByText("member-0@example.com")
    await actor.click(screen.getByRole("button", { name: "Next page" }))
    await screen.findByText("member-25@example.com")

    await pressRowAction(actor, /^Cancel invitation/)
    await actor.click(screen.getByRole("button", { name: "Cancel invitation" }))

    expect(await screen.findByText("member-0@example.com")).toBeInTheDocument()
  })

  it("names no workspace as an empty value, not as a cell still loading", async () => {
    mockApi({
      invitations: [
        organizationInvitation({ id: "inv-1", email: "ada@example.com" }),
      ],
    })

    renderTable()
    await screen.findByText("ada@example.com")

    const row = screen.getByRole("row", { name: /ada@example.com/ })
    expect(within(row).getByText("None")).toBeInTheDocument()
  })

  it("does not show one invitation's cancel failure on the next", async () => {
    const actor = userEvent.setup()
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const path = String(input).replace(API_ROOT, "")
        const method = init?.method ?? "GET"
        if (path === "/organizations/me") {
          return jsonResponse(organizationContext({ role: "owner" }))
        }
        if (path.startsWith("/workspaces")) {
          return jsonResponse({ data: [], count: 0 })
        }
        if (path.includes("/member-invitations/") && method === "DELETE") {
          return path.endsWith("inv-1")
            ? jsonResponse(
                { detail: "This invitation was already answered." },
                409,
              )
            : new Response(null, { status: 204 })
        }
        if (path.startsWith("/organizations/me/member-invitations")) {
          const data = [
            organizationInvitation({ id: "inv-1", email: "ada@example.com" }),
            organizationInvitation({ id: "inv-2", email: "grace@example.com" }),
          ]
          return jsonResponse({ data, count: data.length })
        }
        return jsonResponse({})
      }),
    )

    renderTable()
    await screen.findByText("ada@example.com")

    await pressRowAction(
      actor,
      /^Cancel invitation/,
      screen.getByRole("row", { name: /ada@example.com/ }),
    )
    await actor.click(screen.getByRole("button", { name: "Cancel invitation" }))
    expect(await screen.findByText(/already answered/)).toBeInTheDocument()

    await actor.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())

    await pressRowAction(
      actor,
      /^Cancel invitation/,
      screen.getByRole("row", { name: /grace@example.com/ }),
    )
    await screen.findByText(/grace@example.com leaves this list/)
    expect(screen.queryByText(/already answered/)).toBeNull()
  })

  it("asks before it cancels, then withdraws the invitation", async () => {
    const actor = userEvent.setup()
    const requests = mockApi({
      invitations: [
        organizationInvitation({
          id: "inv-1",
          email: "ada@example.com",
        }),
      ],
    })

    renderTable()
    await screen.findByText("ada@example.com")
    await pressRowAction(actor, /^Cancel invitation/)

    expect(
      await screen.findByText(/ada@example.com leaves this list/),
    ).toBeInTheDocument()
    expect(requests.some((one) => one.method === "DELETE")).toBe(false)

    await actor.click(screen.getByRole("button", { name: "Cancel invitation" }))

    await waitFor(() =>
      expect(
        requests.some(
          (one) => one.method === "DELETE" && one.url.includes("inv-1"),
        ),
      ).toBe(true),
    )
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
  })

  it("names who sent the invitation, and says so when that account is gone", async () => {
    mockApi({
      invitations: [
        organizationInvitation({
          id: "inv-1",
          email: "ada@example.com",
          invited_by: {
            user_id: "user-1",
            email: "wei@example.com",
            full_name: "Wei",
          },
        }),
        organizationInvitation({
          id: "inv-2",
          email: "lee@example.com",
          invited_by: null,
        }),
      ],
    })

    renderTable()

    const ada = await screen.findByRole("row", { name: /ada@example.com/ })
    expect(within(ada).getByText("Wei")).toBeInTheDocument()
    const lee = screen.getByRole("row", { name: /lee@example.com/ })
    expect(within(lee).getByText("A deleted account")).toBeInTheDocument()
  })

  it("reads one workspace's invitations with the role each brings there", async () => {
    const requests = mockApi({
      invitations: [
        organizationInvitation({
          id: "inv-1",
          email: "ada@example.com",
          role: "member",
          workspaces: [{ workspace_id: "ws-1", role: "admin" }],
        }),
        organizationInvitation({
          id: "inv-2",
          email: "kim@example.com",
          role: "admin",
          workspaces: [],
        }),
      ],
    })

    renderTable({ workspaceId: "ws-1", canAct: false })

    const ada = await screen.findByRole("row", { name: /ada@example.com/ })
    expect(within(ada).getByText("Admin")).toBeInTheDocument()
    const kim = screen.getByRole("row", { name: /kim@example.com/ })
    expect(within(kim).getByText("Organization admin")).toBeInTheDocument()
    expect(
      screen.queryByRole("columnheader", { name: "Workspaces" }),
    ).toBeNull()
    expect(screen.queryByRole("columnheader", { name: "Actions" })).toBeNull()
    expect(screen.queryByRole("button", { name: /^Actions for/ })).toBeNull()

    const listed = requests.filter((one) =>
      one.url.includes("/member-invitations"),
    )
    expect(
      listed.every(
        (one) =>
          new URL(one.url, "http://localhost").searchParams.get(
            "workspace_id",
          ) === "ws-1",
      ),
    ).toBe(true)
    expect(requests.some((one) => one.url.includes("/workspaces"))).toBe(false)
  })

  it("says when nobody is waiting on an invitation to the workspace", async () => {
    mockApi({ invitations: [] })

    renderTable({ workspaceId: "ws-1", canAct: false })

    expect(
      await screen.findByText(
        "Nobody is waiting on an invitation to this workspace.",
      ),
    ).toBeInTheDocument()
  })

  it("leaves an owner invitation for an owner to cancel", async () => {
    const actor = userEvent.setup()
    mockApi({
      callerRole: "admin",
      invitations: [
        organizationInvitation({ email: "ada@example.com", role: "owner" }),
      ],
    })

    renderTable()
    const row = await screen.findByRole("row", { name: /ada@example.com/ })

    const item = await getRowMenuItem(actor, /^Cancel invitation/, row)
    expect(
      await screen.findByText("An owner invitation is an owner's to cancel."),
    ).toBeInTheDocument()
    expect(item).toHaveAttribute("aria-disabled", "true")

    await actor.keyboard("{Escape}")
  })
})
