import { FiBox } from "react-icons/fi"
import { describe, expect, it } from "vitest"

import { DEPLOYMENT_NAV_SECTIONS, ORG_NAV_SECTIONS } from "./registry"
import { searchSettings, settingsEntries } from "./settingsEntries"
import type { NavItem } from "./types"

const itemsOf = (sections: typeof ORG_NAV_SECTIONS) =>
  sections.flatMap((section) => section.items)

function entries(overrides: Partial<Parameters<typeof settingsEntries>[0]>) {
  return settingsEntries({
    workspaceId: "ws-1",
    organizationItems: itemsOf(ORG_NAV_SECTIONS),
    deploymentItems: itemsOf(DEPLOYMENT_NAV_SECTIONS),
    isVisible: () => true,
    hasPasskeys: true,
    ...overrides,
  })
}

const find = (query: string, overrides = {}) =>
  searchSettings(query, entries(overrides)).map(
    ({ entry, caption }) => `${entry.label} (${caption})`,
  )

describe("settings search", () => {
  it("finds a page by the start of any word of its name, in any order", () => {
    expect(find("roles mem")).toEqual(["Members & roles (Organization)"])
    expect(find("embers")).toEqual([])
  })

  it("says which group each of two pages of one name is in", () => {
    expect(find("general")).toEqual([
      "General (Workspace)",
      "General (Organization)",
    ])
    expect(find("organization general")).toEqual(["General (Organization)"])
  })

  it("finds a page by what it holds, and says what matched", () => {
    expect(find("password")).toEqual([
      "Account settings (Dashboard password · Account)",
      "Accounts (Password link · Deployment)",
    ])
  })

  it("puts a page named for the query before one that only holds it", () => {
    const [first] = find("spend")
    expect(first).toBe("Spend & budgets (Organization)")
  })

  it("names a nested page's parent, and finds it by the parent", () => {
    expect(find("inference")).toEqual(["Inference (Organization · Providers)"])
    expect(find("providers").slice(0, 2)).toEqual([
      "Inference (Organization · Providers)",
      "Web search (Organization · Providers)",
    ])
  })

  it("wears the parent's name when one nested page is left, as the rail does", () => {
    const item: NavItem = {
      to: "/organization/provider-keys",
      label: "Providers",
      icon: FiBox,
      children: [
        { to: "/organization/provider-keys", label: "Inference", icon: FiBox },
      ],
    }
    expect(find("providers", { organizationItems: [item] })[0]).toBe(
      "Providers (Organization)",
    )
  })

  it("never names a page the rail does not offer", () => {
    expect(
      find("accounts", {
        isVisible: (item: NavItem) => item.to !== "/admin/accounts",
      }),
    ).toEqual([])
    expect(find("general", { workspaceId: undefined })).toEqual([
      "General (Organization)",
    ])
    expect(find("passkeys", { hasPasskeys: false })).toEqual([])
  })

  it("finds nothing for a query with no letters or digits in it", () => {
    expect(find("  ")).toEqual([])
    expect(find("&")).toEqual([])
    expect(find("(.*")).toEqual([])
  })

  it("gives every page its own id", () => {
    const ids = entries({}).map((entry) => entry.id)
    expect(new Set(ids).size).toBe(ids.length)
  })
})
