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
  it("names the access an admin loses, then what keeps it", () => {
    expect(
      demotionWarnings({
        from: "admin",
        role: "member",
        placements: [added(RESEARCH)],
        workspaces: [DESIGN, RESEARCH],
      }),
    ).toEqual([
      "They will lose access to Design. Any API keys they have there will stop working. Restoring the Admin role will not turn those keys back on.",
      "To keep their access, cancel and add them to Design under Edit member first.",
    ])
  })

  it("names every workspace an owner loses, and the role they lose", () => {
    const [lost, keep] = demotionWarnings({
      from: "owner",
      role: "member",
      placements: [added(RESEARCH)],
      workspaces: [DESIGN, RESEARCH, SALES],
    })
    expect(lost).toBe(
      "They will lose access to Design and Sales. Any API keys they have there will stop working. Restoring the Owner role will not turn those keys back on.",
    )
    expect(keep).toBe(
      "To keep their access to any of these, cancel and add them to those workspaces under Edit member first.",
    )
  })

  it("threatens no key where they keep every workspace as they were", () => {
    expect(
      demotionWarnings({
        from: "admin",
        role: "member",
        placements: [added(DESIGN), added(RESEARCH, "admin")],
        workspaces: [DESIGN, RESEARCH],
      }),
    ).toEqual([
      "They were added to every workspace by name, so they keep access to all of them.",
    ])
  })

  it("says a member's own keys stop only where they are a workspace viewer", () => {
    const words = demotionWarnings({
      from: "admin",
      role: "member",
      placements: [added(DESIGN), added(RESEARCH, "viewer")],
      workspaces: [DESIGN, RESEARCH],
    }).join(" ")
    expect(words).toContain("created for themselves in Research will stop")
  })

  it("says a viewer's own keys stop in every workspace they keep", () => {
    const words = demotionWarnings({
      from: "admin",
      role: "viewer",
      placements: [added(DESIGN, "admin"), added(RESEARCH)],
      workspaces: [DESIGN, RESEARCH],
    }).join(" ")
    expect(words).toContain(
      "created for themselves in Design and Research will stop",
    )
  })

  it("still warns where the workspaces could not be read", () => {
    expect(
      demotionWarnings({
        from: "admin",
        role: "member",
        placements: [],
        workspaces: undefined,
      }),
    ).toEqual([
      "They will lose access to every workspace they were not added to by name. Any API keys they have there will stop working. Restoring the Admin role will not turn those keys back on.",
    ])
  })
})
