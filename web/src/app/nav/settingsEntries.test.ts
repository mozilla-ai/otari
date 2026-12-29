import { FiBox } from "react-icons/fi"
import { describe, expect, it } from "vitest"

import { DEPLOYMENT_NAV_SECTIONS, ORG_NAV_SECTIONS } from "./registry"
import { searchSettings, settingsEntries } from "./settingsEntries"
import { SETTINGS_INDEX } from "./settingsIndex"
import type { NavItem } from "./types"

type Options = Parameters<typeof settingsEntries>[0]

const itemsOf = (sections: typeof ORG_NAV_SECTIONS) =>
  sections.flatMap((section) => section.items)

function entries(overrides: Partial<Options> = {}) {
  return settingsEntries({
    index: SETTINGS_INDEX,
    workspaceId: "ws-1",
    organizationItems: itemsOf(ORG_NAV_SECTIONS),
    deploymentItems: itemsOf(DEPLOYMENT_NAV_SECTIONS),
    isVisible: () => true,
    isOperator: true,
    hasPasskeys: true,
    ...overrides,
  })
}

const find = (query: string, overrides: Partial<Options> = {}) =>
  searchSettings(query, entries(overrides)).map(
    ({ label, caption }) => `${label} (${caption})`,
  )

/** Pages alone, for what is about their names. */
const findPage = (query: string, overrides: Partial<Options> = {}) =>
  find(query, { index: {}, ...overrides })

describe("settings search, by page", () => {
  it("finds a page by the start of any word of its name, in any order", () => {
    expect(findPage("roles mem")).toEqual(["Members & roles (Organization)"])
    expect(findPage("embers")).toEqual([])
  })

  it("says which group each of two pages of one name is in", () => {
    expect(findPage("general")).toEqual([
      "General (Workspace)",
      "General (Organization)",
    ])
    expect(findPage("organization general")).toEqual(["General (Organization)"])
  })

  it("names a nested page's parent, and finds it by the parent", () => {
    expect(findPage("inference")).toEqual([
      "Inference (Organization · Providers)",
    ])
    expect(findPage("providers").slice(0, 2)).toEqual([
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
    expect(findPage("providers", { organizationItems: [item] })[0]).toBe(
      "Providers (Organization)",
    )
  })

  it("finds nothing for a query with no letters or digits in it", () => {
    expect(find("  ")).toEqual([])
    expect(find("&")).toEqual([])
    expect(find("(.*")).toEqual([])
  })
})

describe("settings search, by what is on a page", () => {
  // Each is something a person would type and the page that has it, against the
  // index the build writes. A page that loses the words fails here.
  it.each([
    ["password", "/account"],
    ["dark", "/account"],
    ["theme", "/account"],
    ["access token", "/account"],
    ["mfa", "/account"],
    ["picture", "/account"],
    ["delete account", "/account"],
    ["trace content", "workspace:general"],
    ["tool output", "workspace:general"],
    ["workspace budget", "workspace:general"],
    ["zdr", "workspace:providers"],
    ["data residency", "workspace:providers"],
    ["blocked providers", "/organization/provider-access"],
    ["create workspace", "/workspaces"],
    ["invite", "/organization/members"],
    ["add user", "/organization/members"],
    ["claim domain", "/organization/domains"],
    ["dns", "/organization/domains"],
    ["okta", "/organization/sso"],
    ["redirect uri", "/organization/sso"],
    ["client secret", "/organization/sso"],
    ["spend cap", "/budgets"],
    ["ceiling", "/budgets"],
    ["cache read", "/organization/provider-keys"],
    ["base url", "/organization/provider-keys"],
    ["add mcp", "/organization/mcp-servers"],
    ["mandate", "/organization/guardrails"],
    ["rename organization", "/organization"],
    ["maintenance", "/settings"],
    ["smtp", "/settings"],
    ["master key", "/settings"],
    ["rpm", "/settings"],
    ["blocked emails", "/admin/accounts"],
    ["terms of service", "/admin/hosted-providers"],
    ["searxng", "/admin/web-search"],
    ["email alerts", "/health-checks"],
    ["uptime", "/health-checks"],
  ])("finds %s in the first five results", (query, id) => {
    const found = searchSettings(query, entries()).slice(0, 5)
    expect(found.map(({ entry }) => entry.id)).toContain(id)
  })

  it.each([
    ["passwords", "Dashboard password"],
    ["emails domains", "Email domains"],
    ["add user", "Invite member"],
    ["spend ceiling", "Spend ceilings"],
    ["ip addresses", "IP address"],
  ])("finds %s as %s", (query, label) => {
    const found = searchSettings(query, entries()).slice(0, 5)
    expect(found.map((one) => one.label)).toContain(label)
  })

  it("keeps a workspace's budgets for an operator, as its page does", () => {
    const budgets = (isOperator: boolean) =>
      searchSettings("budget", entries({ isOperator })).filter(
        ({ entry }) => entry.id === "workspace:general",
      )
    expect(budgets(true)).not.toEqual([])
    expect(budgets(false)).toEqual([])
    const listed = (isOperator: boolean) =>
      searchSettings("budget", entries({ isOperator }))
        .filter(({ entry, item }) => entry.id === "/workspaces" && item)
        .map(({ label }) => label)
    expect(listed(true)).toEqual(["Default member budget"])
    expect(listed(false)).toEqual([])
  })

  it("does not multiply its work by every synonym in a long query", () => {
    const query =
      "add user limit cost role vendor safety login edit remove theme photo"
    const all = entries()
    const start = performance.now()
    searchSettings(query, all)
    // Uncapped, this takes minutes.
    expect(performance.now() - start).toBeLessThan(2_000)
  })

  it("puts a page named for the query before a setting that is", () => {
    expect(find("spend")[0]).toBe("Spend & budgets (Organization)")
  })

  it("puts a person's own setting before the deployment's and its config", () => {
    const config = [{ key: "password_reset_expiry_hours" }]
    const found = find("password", { config })
    expect(found[0]).toBe("Dashboard password (Account settings · Account)")
    expect(found.at(-1)).toBe(
      "password_reset_expiry_hours (Gateway · Deployment)",
    )
  })

  it("finds a setting by its help, without showing the help", () => {
    const index = {
      "/account": [["Avatar", "Drawn beside your name"]] as const,
    }
    expect(find("drawn beside", { index })).toEqual([
      "Avatar (Account settings · Account)",
    ])
  })

  it("finds the running gateway's config by key and by description", () => {
    const config = [
      { key: "forwarded_allow_ips", description: "Proxies trusted by uvicorn" },
    ]
    const result = "forwarded_allow_ips (Gateway · Deployment)"
    expect(find("forwarded ips", { config })).toContain(result)
    expect(find("uvicorn", { config })).toEqual([result])
  })

  it("never names a page the rail does not offer, or a setting on one", () => {
    const isVisible = (item: NavItem) => item.to !== "/admin/accounts"
    expect(find("blocked emails", { isVisible })).toEqual([])
    expect(
      searchSettings("workspace", entries({ workspaceId: undefined })).some(
        ({ entry }) => entry.id.startsWith("workspace:"),
      ),
    ).toBe(false)
    expect(find("passkeys", { hasPasskeys: false })).toEqual([])
  })

  it("gives every result its own id", () => {
    const ids = searchSettings("a", entries()).map(({ id }) => id)
    expect(new Set(ids).size).toBe(ids.length)
  })
})
