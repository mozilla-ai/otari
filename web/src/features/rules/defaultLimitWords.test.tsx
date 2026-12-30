import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { ruleMenuItems } from "@/features/rules/ruleMenu"
import type { Rule } from "@/features/rules/rules"
import { ScopeCell } from "@/features/rules/ScopeCell"

describe("who a workspace's default limit is said to reach", () => {
  it("names each person added to the workspace, not everyone in it", () => {
    render(
      <ScopeCell
        scope={{
          kind: "each",
          teams: ["Design"],
          count: 3,
          includesYou: false,
          isDefault: true,
        }}
      />,
    )
    expect(screen.getByText("Each person added to Design")).toBeVisible()
  })

  it("does not say it of a budget picked for some of them", () => {
    render(
      <ScopeCell
        scope={{
          kind: "each",
          teams: ["Design"],
          count: 1,
          includesYou: false,
          isDefault: false,
        }}
      />,
    )
    expect(screen.getByText("People in Design")).toBeVisible()
  })

  it("says nobody is left where every holder of a picked budget has gone", () => {
    render(
      <ScopeCell
        scope={{
          kind: "each",
          teams: [],
          count: 0,
          includesYou: false,
          isDefault: false,
        }}
      />,
    )
    expect(screen.getByText("Nobody now")).toBeVisible()
    expect(screen.queryByText("People in ")).toBeNull()
    expect(screen.queryByText("0")).toBeNull()
  })

  it("says the same in the rule's menu", () => {
    const rule = { teamDefault: { team: "Design" } } as Rule
    expect(ruleMenuItems(rule, ["change-default"], () => {})[0]).toMatchObject({
      label: "Change default limit…",
      hint: "For each person added to Design, now or later",
    })
  })
})
