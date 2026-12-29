import { describe, expect, it } from "vitest"

import { settingsIn } from "../../../settingsIndex"
import { SETTINGS_INDEX } from "./settingsIndex"

const read = (jsx: string) => settingsIn(jsx, "Page.tsx")

describe("the settings index", () => {
  it("reads headings, labels with their help, buttons, columns and choices", () => {
    expect(
      read(`
        const LABEL = "Keep content"
        const columns = [{ header: "Last sign-in", cell: () => null }]
        const modes = [{ value: "dark", label: "Dark" }]
        const page = <>
          <h2 className="text-title">Delete account</h2>
          <SettingRow label={LABEL} help={<>Kept for <b>30 days</b>.</>} />
          <Button><FiPlus /> Invite member</Button>
          <Field label="Note (optional)" />
        </>`),
    ).toEqual([
      ["Last sign-in"],
      ["Dark"],
      ["Delete account"],
      ["Keep content", "Kept for 30 days."],
      ["Invite member"],
      ["Note"],
    ])
  })

  it("leaves out words known only live, states, and words on every page", () => {
    expect(
      read(`const page = <>
        <h2>{name} models</h2>
        <EmptyState title="Nothing here" />
        <h2>No connection yet</h2>
        <Button onPress={() => toast({ title: "Key archived" })}>Save</Button>
      </>`),
    ).toEqual([])
  })

  it("is written by the build, for every page of the rail that says anything", () => {
    expect(Object.keys(SETTINGS_INDEX).sort()).toEqual([
      "/account",
      "/admin/accounts",
      "/admin/budgets",
      "/admin/code-execution",
      "/admin/hosted-providers",
      "/admin/recommender",
      "/admin/web-search",
      "/budgets",
      "/health-checks",
      "/organization",
      "/organization/domains",
      "/organization/guardrails",
      "/organization/mcp-servers",
      "/organization/members",
      "/organization/provider-access",
      "/organization/provider-keys",
      "/organization/sso",
      "/organization/web-search-keys",
      "/settings",
      "/workspaces",
      "workspace:general",
      "workspace:providers",
    ])
  })
})
