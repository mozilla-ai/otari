import { describe, expect, it } from "vitest"
import type { OrganizationInvitation, OrganizationMember } from "@/client"
import {
  type Addition,
  addableMembers,
  additionResults,
  addressProblem,
  EXPIRED_NEEDS_ORGANIZATION_MANAGER,
  entryStatus,
  type InvitationLookup,
  invitationRoleFor,
  NEEDS_ORGANIZATION_MANAGER,
  NOT_CHECKED,
  organizationManagerLabel,
  orgRoleNote,
  planAdditions,
  replacementNote,
  resultTitle,
  WORKSPACE_ROLE_OPTIONS,
  workspaceNames,
  workspaceRoleOf,
} from "@/features/people/addPeople"
import { MAX_ADDRESSES } from "@/shared/api/organizations"
import { organizationInvitation, organizationMember } from "@/tests/fixtures"

const WS = "ws-prod"
const NAMES = new Map([
  [WS, "Prod"],
  ["ws-other", "Data"],
])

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

function invitation(
  email: string,
  overrides: Partial<OrganizationInvitation> = {},
): OrganizationInvitation {
  return organizationInvitation({
    id: `inv-${email}`,
    email,
    role: "member",
    state: "pending",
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
const MEMBERS = [toto, here]

const pendingHere = invitation("pending@example.com", {
  workspaces: [{ workspace_id: WS, role: "viewer" }],
})
const pendingElsewhere = invitation("elsewhere@example.com", {
  workspaces: [{ workspace_id: "ws-other", role: "member" }],
})
const pendingAdmin = invitation("kim@example.com", { role: "admin" })
const lapsedAdmin = invitation("lapsed@example.com", {
  role: "admin",
  state: "expired",
  workspaces: [{ workspace_id: "ws-other", role: "admin" }],
})
const INVITATIONS = [pendingHere, pendingElsewhere, pendingAdmin, lapsedAdmin]

/** A lookup that has answered for every address given. */
function answered(
  addresses: readonly string[],
  invitations: readonly OrganizationInvitation[] = INVITATIONS,
): InvitationLookup {
  const asked = new Set(addresses.map((one) => one.toLowerCase()))
  return {
    addresses: asked,
    invitations: invitations.filter((one) => asked.has(one.email)),
  }
}

const plan = (
  addresses: string[],
  {
    canInvite = true,
    picked = [] as string[],
    members = MEMBERS,
    invitations = answered(addresses),
  } = {},
) =>
  planAdditions({
    addresses,
    pickedUserIds: picked,
    members,
    invitations,
    workspaceId: WS,
    canInvite,
    names: NAMES,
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

  it("holds an address until its invitations are looked up", () => {
    const steps = plan(["new@example.com"], {
      invitations: { addresses: new Set(), invitations: [] },
    })
    expect(steps).toEqual([{ kind: "checking", label: "new@example.com" }])
    expect(entryStatus(steps[0], true).word).toBe("Checking")
  })

  it("says an address could not be checked when the lookup failed, rather than waiting on it", () => {
    const steps = plan(["new@example.com"], {
      invitations: { addresses: new Set(), invitations: [], isFailed: true },
    })
    expect(steps).toEqual([
      { kind: "refuse", label: "new@example.com", detail: NOT_CHECKED },
    ])
    expect(entryStatus(steps[0], true).word).toBe("Not checked")
  })

  it("says plainly when someone is already invited to the workspace", () => {
    expect(plan(["pending@example.com"])[0]).toEqual({
      kind: "skip",
      label: "pending@example.com",
      detail:
        "Already invited, as a Member of the organization, with Prod as a Viewer.",
      invitation: pendingHere,
    })
  })

  it("tells a caller who cannot invite who can act on an invitation here", () => {
    expect(
      plan(["pending@example.com"], { canInvite: false })[0],
    ).toMatchObject({
      kind: "skip",
      detail:
        "Already invited, as a Member of the organization, with Prod as a Viewer. An organization owner or admin can send it again or cancel it.",
    })
  })

  it("counts an invitation to manage the organization as one to this workspace", () => {
    expect(plan(["kim@example.com"])[0]).toMatchObject({
      kind: "skip",
      detail:
        "Already invited, as an Admin of the organization, which is in every workspace.",
    })
  })

  it("refuses someone whose live invitation names another workspace, by name", () => {
    expect(plan(["elsewhere@example.com"])[0]).toEqual({
      kind: "refuse",
      label: "elsewhere@example.com",
      detail:
        "Already invited, as a Member of the organization, with Data as a Member. Add them here once they accept, or cancel it and invite them again.",
      invitation: pendingElsewhere,
    })
  })

  it("invites again someone whose invitation expired, carrying what it offered", () => {
    expect(plan(["lapsed@example.com"])).toEqual([
      { kind: "invite", label: "lapsed@example.com", replaces: lapsedAdmin },
    ])
  })

  it("tells a caller who cannot invite that an expired invitation needs an organization manager", () => {
    expect(plan(["lapsed@example.com"], { canInvite: false })).toEqual([
      {
        kind: "refuse",
        label: "lapsed@example.com",
        detail: EXPIRED_NEEDS_ORGANIZATION_MANAGER,
        invitation: lapsedAdmin,
      },
    ])
    expect(
      entryStatus(plan(["lapsed@example.com"], { canInvite: false })[0], true),
    ).toEqual({ word: "Invitation expired", tone: "danger" })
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
    expect(plan(["gone@mozilla.ai"], { members: [ended] })).toEqual([
      { kind: "invite", label: "gone@mozilla.ai" },
    ])
  })
})

describe("replacementNote", () => {
  it("names the old role and workspaces beside the new ones before anything is sent", () => {
    expect(
      replacementNote({
        replaces: lapsedAdmin,
        role: "member",
        workspaceId: WS,
        workspaceName: "Prod",
        names: NAMES,
      }),
    ).toBe(
      "Their invitation expired. It offered an Admin of the organization, which is in every workspace. Inviting them replaces it with a Member of the organization, with Prod as a Member only.",
    )
  })

  it("counts a workspace it cannot name rather than leaving it out", () => {
    expect(
      replacementNote({
        replaces: invitation("x@example.com", {
          state: "expired",
          workspaces: [{ workspace_id: "ws-unknown", role: "admin" }],
        }),
        role: "viewer",
        workspaceId: WS,
        workspaceName: "Prod",
        names: new Map(),
      }),
    ).toBe(
      "Their invitation expired. It offered a Member of the organization, with one other workspace. Inviting them replaces it with a Viewer of the organization, with Prod as a Viewer only.",
    )
  })

  it("is shown on the address before submit, not only after", () => {
    const [step] = plan(["lapsed@example.com"])
    expect(entryStatus(step, true)).toEqual({
      word: "Invitation expired",
      tone: "warning",
    })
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
  it("reads the role held in the workspace", () => {
    expect(workspaceRoleOf(here, WS)).toBe("admin")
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

  it("refuses more addresses than one request may name", () => {
    const many = Array.from(
      { length: MAX_ADDRESSES + 1 },
      (_, at) => `p${at}@example.com`,
    )
    expect(addressProblem(many, 0)).toBe("Enter at most 100 addresses at once.")
    expect(addressProblem(many.slice(1), 0)).toBeUndefined()
  })
})

const WHERE = { workspaceId: WS, workspaceName: "Prod", names: NAMES }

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
      ...WHERE,
      added: [undefined],
      invited: {
        issued: [
          {
            accept_link: "/invite/abc",
            email: "new@example.com",
            invitation: organizationInvitation({ email: "new@example.com" }),
          },
        ],
        refused: [
          {
            email: "bad@example.com",
            detail: "Blocked address",
            code: "blocked_email",
          },
        ],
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
      ...WHERE,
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
      ...WHERE,
      added: [],
      invited: { error: "Forbidden" },
    })
    expect(results.map((one) => one.detail)).toEqual(["Forbidden", "Forbidden"])
  })

  it("says the deployment is sending the invitation when no link comes back", () => {
    const [one] = additionResults({
      plan: plan(["new@example.com"]),
      role: "member",
      ...WHERE,
      added: [],
      invited: {
        issued: [
          {
            accept_link: null,
            email: "new@example.com",
            invitation: organizationInvitation({ email: "new@example.com" }),
          },
        ],
        refused: [],
      },
    })

    expect(one.detail).toBe("An invitation email is on its way.")
  })

  it("says what the expired invitation offered beside what replaced it", () => {
    const [one] = additionResults({
      plan: plan(["lapsed@example.com"]),
      role: "member",
      ...WHERE,
      added: [],
      invited: {
        issued: [
          {
            accept_link: null,
            email: "lapsed@example.com",
            invitation: invitation("lapsed@example.com"),
          },
        ],
        refused: [],
      },
    })
    expect(one).toEqual({
      label: "lapsed@example.com",
      status: "invited",
      detail:
        "Their expired invitation offered an Admin of the organization, which is in every workspace. This one offers a Member of the organization, with Prod as a Member only. An invitation email is on its way.",
      acceptLink: undefined,
    })
  })

  it("sends nothing for an address it never checked", () => {
    const steps: Addition[] = [{ kind: "checking", label: "x@example.com" }]
    expect(
      additionResults({
        plan: steps,
        role: "member",
        ...WHERE,
        added: [],
        invited: undefined,
      }),
    ).toEqual([
      {
        label: "x@example.com",
        status: "failed",
        detail: "Their invitations were not checked, so nothing was sent.",
      },
    ])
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

  it.each(["owner", "admin"])(
    "counts an organization %s who was not added as already in the workspace",
    (role) => {
      const ada = member("ada", { role })
      expect(addableMembers([ada, toto], WS)).toEqual([toto])
      expect(plan(["ada@mozilla.ai"], { members: [ada] })).toEqual([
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
    const steps = plan(["vera@mozilla.ai"], { members: [viewer] })
    const [added] = additionResults({
      plan: steps,
      role: "admin",
      ...WHERE,
      added: [undefined],
      invited: undefined,
    })
    expect(added.status).toBe("added")
    expect(added.detail).toMatch(/Viewer in the organization/)
    expect(
      additionResults({
        plan: steps,
        role: "viewer",
        ...WHERE,
        added: [undefined],
        invited: undefined,
      })[0].detail,
    ).toBeUndefined()
  })
})
