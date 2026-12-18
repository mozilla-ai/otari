import { describe, expect, it } from "vitest"
import {
  budgetSharedWith,
  sharedBudgetWords,
} from "@/features/spend/sharedBudget"
import {
  organizationMember,
  organizationSpendCeiling,
  workspaceBudgetDefault,
} from "@/tests/fixtures"

const NAMES: Record<string, string> = {
  "w-design": "Design",
  "w-research": "Research",
  "w-support": "Support",
}
const ADA = organizationMember({
  workspaces: [
    {
      workspace_id: "w-research",
      workspace_member_id: "ada-in-research",
      workspace_name: "Research",
      role: "member",
    },
    {
      workspace_id: "w-design",
      workspace_member_id: "ada-in-design",
      workspace_name: "Design",
      role: "member",
    },
  ],
})
const shared = (ceilings: Parameters<typeof budgetSharedWith>[0]["ceilings"]) =>
  budgetSharedWith({
    budgetId: "b-1",
    workspaceId: "w-research",
    defaults: [
      {
        workspaceId: "w-research",
        default: workspaceBudgetDefault({ budget_id: "b-1" }),
      },
      {
        workspaceId: "w-support",
        default: workspaceBudgetDefault({ budget_id: "b-1" }),
      },
      {
        workspaceId: "w-design",
        default: workspaceBudgetDefault({ budget_id: "b-other" }),
      },
    ],
    ceilings,
    members: [ADA],
    workspaceName: (id) => NAMES[id] ?? id,
  })

describe("budgetSharedWith", () => {
  it("names the other workspaces that hand the budget out or cap someone with it", () => {
    expect(
      shared([
        organizationSpendCeiling({
          scope_type: "workspace_member",
          scope_id: "ada-in-research",
          budget_id: "b-1",
        }),
        organizationSpendCeiling({
          scope_type: "workspace_member",
          scope_id: "ada-in-design",
          budget_id: "b-1",
        }),
        organizationSpendCeiling({
          scope_type: "workspace_member",
          scope_id: "someone-who-left",
          budget_id: "b-1",
        }),
      ]),
    ).toEqual({
      workspaces: ["Design", "Support"],
      otherLimits: 0,
      isOwnTotal: false,
      ownProviderDefaults: 0,
      ownLeftLimits: 0,
    })
  })

  it("counts a limit outside any workspace that holds the budget", () => {
    expect(
      shared([
        organizationSpendCeiling({
          scope_type: "api_token",
          scope_id: "key-1",
          budget_id: "b-1",
        }),
      ]),
    ).toEqual({
      workspaces: ["Support"],
      otherLimits: 1,
      isOwnTotal: false,
      ownProviderDefaults: 0,
      ownLeftLimits: 0,
    })
  })

  it("names this workspace's own total when the budget is that too", () => {
    expect(
      shared([
        organizationSpendCeiling({
          scope_type: "workspace",
          scope_id: "w-research",
          budget_id: "b-1",
        }),
      ]),
    ).toEqual({
      workspaces: ["Support"],
      otherLimits: 0,
      isOwnTotal: true,
      ownProviderDefaults: 0,
      ownLeftLimits: 0,
    })
  })

  it("counts this workspace's default for one provider key on the same budget", () => {
    const sharing = budgetSharedWith({
      budgetId: "b-1",
      workspaceId: "w-research",
      defaults: [
        {
          workspaceId: "w-research",
          default: workspaceBudgetDefault({ budget_id: "b-1" }),
        },
        {
          workspaceId: "w-research",
          default: workspaceBudgetDefault({
            budget_id: "b-1",
            provider_key_id: "pk-1",
          }),
        },
      ],
      ceilings: [
        organizationSpendCeiling({
          scope_type: "workspace_member",
          scope_id: "ada-in-research",
          budget_id: "b-1",
          provider_key_id: "pk-1",
        }),
      ],
      members: [ADA],
      workspaceName: (id) => NAMES[id] ?? id,
    })
    expect(sharing.ownProviderDefaults).toBe(1)
    expect(sharing.ownLeftLimits).toBe(0)
    expect(sharedBudgetWords(sharing, "Research")).toBe(
      "This budget is also Research’s default limit for one provider key. Saving changes that limit too.",
    )
  })

  it("names a person's limit left on the budget after its default was removed", () => {
    const sharing = budgetSharedWith({
      budgetId: "b-1",
      workspaceId: "w-research",
      defaults: [
        {
          workspaceId: "w-research",
          default: workspaceBudgetDefault({ budget_id: "b-1" }),
        },
      ],
      ceilings: [
        organizationSpendCeiling({
          scope_type: "workspace_member",
          scope_id: "ada-in-research",
          budget_id: "b-1",
          provider_key_id: "pk-1",
        }),
        organizationSpendCeiling({
          scope_type: "workspace_member",
          scope_id: "ada-in-research",
          budget_id: "b-1",
          provider_key_id: null,
        }),
      ],
      members: [ADA],
      workspaceName: (id) => NAMES[id] ?? id,
    })
    expect(sharing.ownLeftLimits).toBe(1)
    expect(sharedBudgetWords(sharing, "Research")).toBe(
      "This budget also sets 1 other limit on a person in Research. Saving changes that limit too.",
    )
  })
})

describe("sharedBudgetWords", () => {
  it("says nothing for a budget nothing else holds", () => {
    expect(
      sharedBudgetWords(
        {
          workspaces: [],
          otherLimits: 0,
          isOwnTotal: false,
          ownProviderDefaults: 0,
          ownLeftLimits: 0,
        },
        "Research",
      ),
    ).toBe("")
  })

  it("names one other workspace", () => {
    expect(
      sharedBudgetWords(
        {
          workspaces: ["Support"],
          otherLimits: 0,
          isOwnTotal: false,
          ownProviderDefaults: 0,
          ownLeftLimits: 0,
        },
        "Research",
      ),
    ).toBe(
      "This budget is also the limit in Support. Saving changes that limit too.",
    )
  })

  it("adds limits outside a workspace", () => {
    expect(
      sharedBudgetWords(
        {
          workspaces: ["Support"],
          otherLimits: 2,
          isOwnTotal: false,
          ownProviderDefaults: 0,
          ownLeftLimits: 0,
        },
        "Research",
      ),
    ).toBe(
      "This budget is also the limit in Support. It also sets 2 other limits, on an API key or across the organization. Saving changes those limits too.",
    )
  })

  it("names this workspace's own total first", () => {
    expect(
      sharedBudgetWords(
        {
          workspaces: [],
          otherLimits: 0,
          isOwnTotal: true,
          ownProviderDefaults: 0,
          ownLeftLimits: 0,
        },
        "Research",
      ),
    ).toBe(
      "This budget is also Research’s limit for the whole workspace. Saving changes that limit too.",
    )
  })
})
