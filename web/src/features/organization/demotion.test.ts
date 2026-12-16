import { describe, expect, it } from "vitest"
import { demotionWarnings } from "@/features/organization/demotion"

const DESIGN = { id: "w-design", name: "Design" }
const RESEARCH = { id: "w-research", name: "Research" }
const SALES = { id: "w-sales", name: "Sales" }
const added = (one: { id: string; name: string }, role = "member") => ({
  workspace_id: one.id,
  workspace_name: one.name,
  role,
})

describe("demotionWarnings", () => {
  it("names every workspace they were not added to", () => {
    const words = demotionWarnings({
      role: "member",
      placements: [added(RESEARCH)],
      workspaces: [DESIGN, RESEARCH, SALES],
    }).join(" ")
    expect(words).toContain("They lose Design and Sales,")
    expect(words).not.toContain("Research")
  })

  it("threatens no key where they keep every workspace as they were", () => {
    expect(
      demotionWarnings({
        role: "member",
        placements: [added(DESIGN), added(RESEARCH, "admin")],
        workspaces: [DESIGN, RESEARCH],
      }),
    ).toEqual([
      "They were added to every workspace by name, so they stay in all of them.",
    ])
  })

  it("says a member's own keys stop only where they are a workspace viewer", () => {
    const words = demotionWarnings({
      role: "member",
      placements: [added(DESIGN), added(RESEARCH, "viewer")],
      workspaces: [DESIGN, RESEARCH],
    }).join(" ")
    expect(words).toContain("created for themselves in Research stop")
  })

  it("says a viewer's own keys stop in every workspace they keep", () => {
    const words = demotionWarnings({
      role: "viewer",
      placements: [added(DESIGN, "admin"), added(RESEARCH)],
      workspaces: [DESIGN, RESEARCH],
    }).join(" ")
    expect(words).toContain(
      "created for themselves in Design and Research stop",
    )
  })

  it("still warns where the workspaces could not be read", () => {
    expect(
      demotionWarnings({
        role: "member",
        placements: [],
        workspaces: undefined,
      })[0],
    ).toMatch(
      /^They lose every workspace they were not added to by name\. .*does not turn those keys on again\.$/,
    )
  })
})
