// @vitest-environment node
import {
  mkdirSync,
  mkdtempSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from "node:fs"
import { tmpdir } from "node:os"
import { dirname, join } from "node:path"
import { afterEach, describe, expect, it } from "vitest"

import { buildSettingsIndex, settingsIn } from "../../../settingsIndex"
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
        <h2>Access token created</h2>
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

describe("building the index", () => {
  let folder = ""
  afterEach(() => rmSync(folder, { recursive: true, force: true }))

  /** Under `/app/web`, where the image is built. */
  const build = async (files: Record<string, string>) => {
    folder = realpathSync(mkdtempSync(join(tmpdir(), "settings-index-")))
    const source = join(folder, "app/web/src")
    for (const [name, text] of Object.entries({
      "features/workspaces/WorkspaceGeneralForm.tsx": "",
      "features/workspaces/access/WorkspaceAccessSection.tsx": "",
      ...files,
    })) {
      mkdirSync(dirname(join(source, name)), { recursive: true })
      writeFileSync(join(source, name), text)
    }
    const read: string[] = []
    const index = await buildSettingsIndex(
      [join(source, "routes")],
      async (specifier) =>
        specifier.startsWith("@/")
          ? `${join(source, specifier.slice(2))}.tsx`
          : undefined,
      (file) => read.push(file.slice(source.length + 1)),
    )
    return { index, read }
  }

  const ROUTE = `import { Page } from "@/features/account/Page"
    export const Route = createFileRoute("/account")({ component: Page })`

  it("reads a page's parts wherever the checkout is, and reports each file", async () => {
    const { index, read } = await build({
      "routes/account.tsx": ROUTE,
      "features/account/Page.tsx": `import { Shared } from "@/shared/Shared"
        export function Page() { return <h2>Passkeys</h2> }`,
      "shared/Shared.tsx": "export const Shared = () => <h2>Anything</h2>",
    })
    expect(index).toEqual({ "/account": [["Passkeys"]] })
    expect(read).toContain("features/account/Page.tsx")
  })
})
