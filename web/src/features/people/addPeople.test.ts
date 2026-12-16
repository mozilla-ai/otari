import { describe, expect, it } from "vitest"
import type { OrganizationMember } from "@/client"
import {
  addableMembers,
  additionResults,
  addressProblem,
  EXPIRED_NEEDS_ORGANIZATION_MANAGER,
  invitationExpired,
  invitationRoleFor,
  NEEDS_ORGANIZATION_MANAGER,
  organizationManagerLabel,
  orgRoleNote,
  planAdditions,
  resultTitle,
  WORKSPACE_ROLE_OPTIONS,
  workspaceNames,
  workspaceRoleOf,
} from "@/features/people/addPeople"
import { organizationMember } from "@/tests/fixtures"

const WS = "ws-prod"
const NOW = Date.parse("2026-12-15T12:00:00Z")
const LIVE = "2026-12-20T00:00:00Z"
const LAPSED = "2026-12-01T00:00:00Z"

function member(
  name: string,
  overrides: Partial<OrganizationMember> = {},
): OrganizationMember {
  return organizationMember({
    organization_member_id: `om-${name}`,
    user_id: `user-${name}`,
    email: `${name}@mozilla.ai`,
    full_name: name,
    role: "member",
    status: "active",
    workspaces: [],
    ...overrides,
  })
}

const toto = member("toto")
const here = member("here", {
  workspaces: [
    {
      workspace_id: WS,
      workspace_name: "Prod",
      workspace_member_id: "wm-here",
      role: "admin",
    },
  ],
})
const pendingHere = member("pending", {
  status: "invited",
  invitation_id: "inv-pending",
  invitation_expires_at: LIVE,
  pending_workspaces: [{ workspace_id: WS, role: "viewer" }],
})
const pendingElsewhere = member("elsewhere", {
  status: "invited",
  invitation_id: "inv-elsewhere",
  invitation_expires_at: LIVE,
  pending_workspaces: [{ workspace_id: "ws-other", role: "member" }],
})
const lapsedHere = member("lapsedhere", {
  status: "invited",
  role: "viewer",
  invitation_id: "inv-lapsed-here",
  invitation_expires_at: LAPSED,
  pending_workspaces: [{ workspace_id: WS, role: "viewer" }],
})
const lapsedElsewhere = member("lapsedelsewhere", {
  status: "invited",
  role: "admin",
  invitation_id: "inv-lapsed-elsewhere",
  invitation_expires_at: LAPSED,
  pending_workspaces: [{ workspace_id: "ws-other", role: "member" }],
})
const MEMBERS = [
  toto,
  here,
  pendingHere,
  pendingElsewhere,
  lapsedHere,
  lapsedElsewhere,
]

const plan = (
  addresses: string[],
  {
    canInvite = true,
    picked = [] as string[],
    names = new Map<string, string>(),
  } = {},
) =>
  planAdditions({
    addresses,
    pickedUserIds: picked,
    members: MEMBERS,
    workspaceId: WS,
    canInvite,
    now: NOW,
    names,
  })

describe("planAdditions", () => {
  it("adds an existing organization member straight to the workspace", () => {
    expect(plan(["Toto@Mozilla.ai"])).toEqual([
      {
        kind: "add",
        label: "Toto@Mozilla.ai",
        userId: "user-toto",
        orgRole: "member",
      },
    ])
  })

  it("adds a member picked from the organization", () => {
    expect(plan([], { picked: ["user-toto"] })).toEqual([
      {
        kind: "add",
        label: "toto@mozilla.ai",
        userId: "user-toto",
        orgRole: "member",
      },
    ])
  })

  it("plans someone picked and typed once", () => {
    expect(plan(["toto@mozilla.ai"], { picked: ["user-toto"] })).toHaveLength(1)
  })

  it("says plainly when someone is already in the workspace", () => {
    expect(plan(["here@mozilla.ai"])).toEqual([
      {
        kind: "skip",
        label: "here@mozilla.ai",
        detail: "Already in this workspace.",
      },
    ])
  })

  it("says plainly when someone is already invited to the workspace", () => {
    expect(plan(["pending@mozilla.ai"])[0]).toMatchObject({
      kind: "skip",
      detail: "Already invited to this workspace.",
    })
  })

  it("refuses someone whose live invitation names another workspace", () => {
    expect(plan(["elsewhere@mozilla.ai"])[0]).toMatchObject({
      kind: "refuse",
      detail:
        "Has a pending invitation to the organization. Add them here once they accept it.",
    })
  })

  it("names the workspaces a live invitation covers when their names are known", () => {
    const names = new Map([["ws-other", "Data"]])
    expect(plan(["elsewhere@mozilla.ai"], { names })[0]).toMatchObject({
      kind: "refuse",
      detail:
        "Has a pending invitation to Data, not this workspace. Add them here once they accept it.",
    })
  })

  it("invites again someone whose invitation to this workspace expired", () => {
    expect(plan(["lapsedhere@mozilla.ai"])).toEqual([
      {
        kind: "invite",
        label: "lapsedhere@mozilla.ai",
        expired: { orgRole: "viewer" },
      },
    ])
  })

  it("invites again someone whose invitation to another workspace expired", () => {
    expect(plan(["lapsedelsewhere@mozilla.ai"])).toEqual([
      {
        kind: "invite",
        label: "lapsedelsewhere@mozilla.ai",
        expired: { orgRole: "admin" },
      },
    ])
  })

  it("tells a caller who cannot invite that an expired invitation needs an organization manager", () => {
    expect(
      plan(["lapsedhere@mozilla.ai", "lapsedelsewhere@mozilla.ai"], {
        canInvite: false,
      }),
    ).toEqual([
      {
        kind: "refuse",
        label: "lapsedhere@mozilla.ai",
        detail: EXPIRED_NEEDS_ORGANIZATION_MANAGER,
      },
      {
        kind: "refuse",
        label: "lapsedelsewhere@mozilla.ai",
        detail: EXPIRED_NEEDS_ORGANIZATION_MANAGER,
      },
    ])
  })

  it("invites an address the organization does not know", () => {
    expect(plan(["new@example.com"])).toEqual([
      { kind: "invite", label: "new@example.com" },
    ])
  })

  it("tells a workspace admin who cannot invite that an organization manager has to", () => {
    expect(plan(["new@example.com"], { canInvite: false })).toEqual([
      {
        kind: "refuse",
        label: "new@example.com",
        detail: NEEDS_ORGANIZATION_MANAGER,
      },
    ])
    // Existing members are still theirs to add.
    expect(plan(["toto@mozilla.ai"], { canInvite: false })[0].kind).toBe("add")
  })

  it("invites the address of a membership that ended, which restores it", () => {
    const ended = member("gone", { status: "suspended" })
    expect(
      planAdditions({
        addresses: ["gone@mozilla.ai"],
        pickedUserIds: [],
        members: [ended],
        workspaceId: WS,
        canInvite: true,
        now: NOW,
      }),
    ).toEqual([{ kind: "invite", label: "gone@mozilla.ai" }])
  })
})

describe("invitationExpired", () => {
  it("reads an invited row's expiry against the time given", () => {
    expect(invitationExpired(lapsedHere, NOW)).toBe(true)
    expect(invitationExpired(pendingHere, NOW)).toBe(false)
    expect(invitationExpired(toto, NOW)).toBe(false)
  })
})

describe("workspaceNames", () => {
  it("collects names from placements and the caller's own workspaces", () => {
    const names = workspaceNames([here], [{ workspace_id: "ws-x", name: "X" }])
    expect(names.get(WS)).toBe("Prod")
    expect(names.get("ws-x")).toBe("X")
  })
})

describe("workspace roles", () => {
  it("reads an invited person's role from their invitation over an old placement", () => {
    // Removed from the organization as a workspace Admin, then invited back
    // to the same workspace as a Viewer: the roster carries both.
    const reinvited = member("back", {
      status: "invited",
      invitation_id: "inv-back",
      invitation_expires_at: LIVE,
      workspaces: [
        {
          workspace_id: WS,
          workspace_name: "Prod",
          workspace_member_id: "wm-back",
          role: "admin",
        },
      ],
      pending_workspaces: [{ workspace_id: WS, role: "viewer" }],
    })
    expect(workspaceRoleOf(reinvited, WS)).toBe("viewer")
    // An active member's placement still wins over any leftover offer.
    expect(workspaceRoleOf({ ...reinvited, status: "active" }, WS)).toBe(
      "admin",
    )
  })

  it("reads the role held, then the role an invitation grants", () => {
    expect(workspaceRoleOf(here, WS)).toBe("admin")
    expect(workspaceRoleOf(pendingHere, WS)).toBe("viewer")
    expect(workspaceRoleOf(toto, WS)).toBeUndefined()
  })

  it("never invites anyone into managing the organization", () => {
    expect(invitationRoleFor("owner")).toBe("member")
    expect(invitationRoleFor("admin")).toBe("member")
    expect(invitationRoleFor("member")).toBe("member")
    expect(invitationRoleFor("viewer")).toBe("viewer")
  })

  it("describes every role at the workspace's level", () => {
    expect(WORKSPACE_ROLE_OPTIONS.map((option) => option.value)).toEqual([
      "member",
      "viewer",
      "admin",
      "owner",
    ])
    for (const option of WORKSPACE_ROLE_OPTIONS) {
      expect(option.description).not.toMatch(/every workspace|billing/i)
    }
  })
})

describe("addressProblem", () => {
  it("asks for someone when nothing is given", () => {
    expect(addressProblem([], 0)).toMatch(/Pick someone/)
    expect(addressProblem([], 1)).toBeUndefined()
  })

  it("names a malformed address", () => {
    expect(addressProblem(["nope"], 0)).toBe(
      "nope is not an email address. Correct it or take it out.",
    )
  })
})

describe("additionResults", () => {
  it("reports each person in the plan's order", () => {
    const steps = plan([
      "toto@mozilla.ai",
      "here@mozilla.ai",
      "new@example.com",
      "bad@example.com",
    ])
    const results = additionResults({
      plan: steps,
      role: "member",
      added: [undefined],
      invited: {
        invited: [
          {
            invitation_id: "inv-1",
            organization_member_id: "om-new",
            email: "new@example.com",
            role: "member",
            status: "invited",
            mail_sent: false,
            mail_limited: false,
            accept_link: "/invite/abc",
            expires_at: "2026-12-22T00:00:00Z",
            created_at: "2026-12-15T00:00:00Z",
          },
        ],
        failed: [{ email: "bad@example.com", detail: "Blocked address" }],
      },
    })
    expect(results.map((one) => [one.label, one.status])).toEqual([
      ["toto@mozilla.ai", "added"],
      ["here@mozilla.ai", "here"],
      ["new@example.com", "invited"],
      ["bad@example.com", "failed"],
    ])
    expect(results[2].acceptLink).toBe("/invite/abc")
    expect(results[3].detail).toBe("Blocked address")
    expect(resultTitle(results, "Prod")).toBe("2 of 3 added to Prod")
  })

  it("carries a refused add's reason", () => {
    const results = additionResults({
      plan: plan(["toto@mozilla.ai"]),
      role: "member",
      added: ["Not authorized"],
      invited: undefined,
    })
    expect(results).toEqual([
      { label: "toto@mozilla.ai", status: "failed", detail: "Not authorized" },
    ])
  })

  it("fails every invitation when the invite call itself fails", () => {
    const results = additionResults({
      plan: plan(["a@example.com", "b@example.com"]),
      role: "member",
      added: [],
      invited: { error: "Forbidden" },
    })
    expect(results.map((one) => one.detail)).toEqual(["Forbidden", "Forbidden"])
  })

  it("tells the inviter when nobody was emailed and there is no link", () => {
    const [one] = additionResults({
      plan: plan(["new@example.com", "lapsedhere@mozilla.ai"]),
      role: "member",
      added: [],
      invited: {
        invited: ["new@example.com", "lapsedhere@mozilla.ai"].map((email) => ({
          invitation_id: `inv-${email}`,
          organization_member_id: `om-${email}`,
          email,
          role: "member" as const,
          status: "invited" as const,
          mail_sent: false,
          mail_limited: false,
          accept_link: null,
          expires_at: LIVE,
          created_at: "2026-12-15T00:00:00Z",
        })),
        failed: [],
      },
    })
    expect(one.detail).toBe(
      "Otari did not send the email. They will find the invitation once they sign in with that address.",
    )
    const renewal = additionResults({
      plan: plan(["lapsedhere@mozilla.ai"]),
      role: "viewer",
      added: [],
      invited: {
        invited: [
          {
            invitation_id: "inv-l",
            organization_member_id: "om-l",
            email: "lapsedhere@mozilla.ai",
            role: "viewer",
            status: "invited",
            mail_sent: false,
            mail_limited: true,
            accept_link: null,
            expires_at: LIVE,
            created_at: "2026-12-15T00:00:00Z",
          },
        ],
        failed: [],
      },
    })[0]
    expect(renewal.detail).toBe(
      "Their earlier invitation had expired, so this is a new one. Otari held the email back: this organization or this address has had its share of invitation emails for today. They will find the invitation once they sign in with that address.",
    )
    expect(renewal.detail).not.toMatch(/was sent/)
  })

  it("says a fresh invitation replaced an expired one", () => {
    const sent = (email: string) => ({
      invitation_id: `inv-${email}`,
      organization_member_id: `om-${email}`,
      email,
      role: "viewer" as const,
      status: "invited" as const,
      mail_sent: true,
      mail_limited: false,
      accept_link: null,
      expires_at: LIVE,
      created_at: "2026-12-15T00:00:00Z",
    })
    const [sameRole, otherRole] = additionResults({
      plan: plan(["lapsedhere@mozilla.ai", "lapsedelsewhere@mozilla.ai"]),
      role: "viewer",
      added: [],
      invited: {
        invited: [
          sent("lapsedhere@mozilla.ai"),
          sent("lapsedelsewhere@mozilla.ai"),
        ],
        failed: [],
      },
    })
    expect(sameRole).toEqual({
      label: "lapsedhere@mozilla.ai",
      status: "invited",
      detail:
        "Their earlier invitation had expired, so a new one was sent. An invitation email is on its way.",
      acceptLink: undefined,
    })
    // The new invitation sets their organization role afresh.
    expect(otherRole.detail).toBe(
      "Their earlier invitation had expired, so a new one was sent. They join the organization as a Viewer, not an Admin. An invitation email is on its way.",
    )
  })

  it("titles a request that only met people already here", () => {
    expect(
      resultTitle([{ label: "here@mozilla.ai", status: "here" }], "Prod"),
    ).toBe("Already in Prod")
    expect(resultTitle([{ label: "x", status: "added" }], "Prod")).toBe(
      "Added to Prod",
    )
  })
})

describe("an organization Viewer", () => {
  it("is read-only as a workspace member", () => {
    expect(orgRoleNote("viewer", "member")?.short).toBe(
      "Organization viewer, read-only",
    )
    expect(orgRoleNote("viewer", "member")?.sentence).toMatch(
      /read-only here and cannot create API keys/,
    )
  })

  it("manages the workspace but holds no API keys as its admin or owner", () => {
    for (const role of ["admin", "owner"]) {
      expect(orgRoleNote("viewer", role)?.sentence).toMatch(
        /can manage this workspace but cannot create API keys/,
      )
    }
  })

  it("says an invited organization admin will be in the workspace once they accept", () => {
    const [step] = planAdditions({
      addresses: ["elsewhere@mozilla.ai"],
      pickedUserIds: [],
      members: [{ ...pendingElsewhere, role: "admin" }],
      workspaceId: WS,
      canInvite: true,
      now: NOW,
    })
    expect(step).toMatchObject({
      detail:
        "Has a pending invitation as organization admin. They are in every workspace once they accept it.",
    })
  })

  it.each(["owner", "admin"])(
    "counts an organization %s who was not added as already in the workspace",
    (role) => {
      const ada = member("ada", { role })
      expect(addableMembers([ada, toto], WS)).toEqual([toto])
      expect(
        planAdditions({
          addresses: ["ada@mozilla.ai"],
          pickedUserIds: [],
          members: [ada],
          workspaceId: WS,
          canInvite: true,
          now: NOW,
        }),
      ).toEqual([
        {
          kind: "skip",
          label: "ada@mozilla.ai",
          detail: `Already in this workspace: an organization ${role} is a member of every one.`,
        },
      ])
    },
  )

  it("leaves an organization owner or admin to their own label, not a note", () => {
    expect(orgRoleNote("admin", "viewer")).toBeUndefined()
    expect(orgRoleNote("owner", "member")).toBeUndefined()
    expect(organizationManagerLabel("admin")).toBe("Organization admin")
    expect(organizationManagerLabel("owner")).toBe("Organization owner")
    expect(organizationManagerLabel("member")).toBeUndefined()
    expect(organizationManagerLabel("viewer")).toBeUndefined()
  })

  it("needs no note as a workspace viewer, and nobody else does", () => {
    expect(orgRoleNote("viewer", "viewer")).toBeUndefined()
    expect(orgRoleNote("viewer", undefined)).toBeUndefined()
    expect(orgRoleNote("member", "admin")).toBeUndefined()
    expect(orgRoleNote("admin", "member")).toBeUndefined()
  })

  it("is told so when added above viewer", () => {
    const viewer = member("vera", { role: "viewer" })
    const steps = planAdditions({
      addresses: ["vera@mozilla.ai"],
      pickedUserIds: [],
      members: [viewer],
      workspaceId: WS,
      canInvite: true,
      now: NOW,
    })
    const [added] = additionResults({
      plan: steps,
      role: "admin",
      added: [undefined],
      invited: undefined,
    })
    expect(added.status).toBe("added")
    expect(added.detail).toMatch(/Viewer in the organization/)
    expect(
      additionResults({
        plan: steps,
        role: "viewer",
        added: [undefined],
        invited: undefined,
      })[0].detail,
    ).toBeUndefined()
  })
})
