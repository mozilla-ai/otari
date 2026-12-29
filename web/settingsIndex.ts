import { readdirSync, readFileSync, realpathSync } from "node:fs"
import { dirname, join } from "node:path"
import ts from "typescript"
import type { Plugin } from "vite"

/**
 * Writes the settings search's index at build time, from what each settings
 * page says. A build without this plugin finds pages by name alone.
 */

/** What something on a page is called, and the help beside it. */
export type IndexedSetting = readonly [label: string, help?: string]

const SETTINGS_ROUTE =
  /^\/(account|settings|budgets|workspaces|health-checks|organization|admin)(\/|$)/

/** The workspace page is two rows of the rail, so each tab is read on its own. */
const TABS: Readonly<Record<string, string>> = {
  "workspace:general": "@/features/workspaces/WorkspaceGeneralForm",
  "workspace:providers": "@/features/workspaces/access/WorkspaceAccessSection",
}

/** Elements whose title says how things stand rather than what can be set. */
const NOT_A_SETTING =
  /^(PageIntro|PageLoading|PageError|EmptyState|EmptyMessage|ErrorBanner|InfoBanner|BackLink|ConfirmDialog|Skeleton|TablePagination|CopyButton|RefreshButton|IconButton|SearchField|Tab|TabRow|Dot|Chip)$/

/** Words that are on every page and so find none of them. */
const FILLER = new Set(
  `
    actions add added address allow answered archive back block
    browse built cancel change check checks clear close confirm
    connect continue copy created decline default delete deny details
    discard dismiss done edit error fields from manage member
    model model_name more name none off popular prompt provider
    reason remove rename request requests reset results restore retry
    save select_all select_none selected send_again sends serving show since
    size status test time tool transport try_again uploaded usage
    viewer withdraw previous_page
  `
    .trim()
    .split(/\s+/)
    .map((word) => word.replace("_", " ")),
)

function tidy(text: string): string {
  return text
    .replace(/&rsquo;|&apos;/g, "’")
    .replace(/&amp;/g, "&")
    .replace(/\s+/g, " ")
    .trim()
}

/** The settings named in one source file. */
export function settingsIn(source: string, fileName: string): IndexedSetting[] {
  const file = ts.createSourceFile(
    fileName,
    source,
    ts.ScriptTarget.Latest,
    true,
    ts.ScriptKind.TSX,
  )
  const constants = new Map<string, string>()
  for (const statement of file.statements) {
    if (!ts.isVariableStatement(statement)) continue
    for (const { name, initializer } of statement.declarationList.declarations)
      if (
        ts.isIdentifier(name) &&
        initializer &&
        ts.isStringLiteralLike(initializer)
      )
        constants.set(name.text, initializer.text)
  }

  /** The words of a node, or undefined when any of them is only known live. */
  const textOf = (node: ts.Node | undefined): string | undefined => {
    if (!node) return undefined
    if (ts.isStringLiteralLike(node)) return node.text
    if (ts.isJsxText(node)) return node.text.replace(/\s+/g, " ")
    if (ts.isIdentifier(node)) return constants.get(node.text)
    if (ts.isJsxExpression(node))
      return node.expression ? textOf(node.expression) : ""
    if (ts.isJsxElement(node) || ts.isJsxFragment(node)) {
      const parts = node.children.map(textOf)
      return parts.includes(undefined) ? undefined : parts.join("")
    }
    // An icon in a button.
    if (ts.isJsxSelfClosingElement(node)) return ""
    return undefined
  }

  const found: IndexedSetting[] = []
  const add = (label: string | undefined, help?: string) => {
    const name = tidy(label ?? "").replace(/( \(optional\))?[….:]*$/, "")
    if (name.length < 3 || name.length > 60) return
    if (!/^\p{Lu}/u.test(name) || FILLER.has(name.toLowerCase())) return
    // "No servers yet", "Access token created" and the like are states of a page.
    if (/^(No|Not|I’ve|Welcome) |\b(created|sent|saved|failed)$/.test(name))
      return
    const about = tidy(help ?? "")
    found.push(about ? [name, about] : [name])
  }

  const visit = (node: ts.Node) => {
    if (ts.isJsxOpeningElement(node) || ts.isJsxSelfClosingElement(node)) {
      const tag = node.tagName.getText()
      if (!NOT_A_SETTING.test(tag)) {
        const attribute = (name: string) => {
          const found = node.attributes.properties.find(
            (one): one is ts.JsxAttribute =>
              ts.isJsxAttribute(one) && one.name.getText() === name,
          )
          return textOf(found?.initializer)
        }
        const help = attribute("help") ?? attribute("description")
        add(attribute("title"), help)
        add(attribute("label"), help)
      }
      if (
        ts.isJsxOpeningElement(node) &&
        /^(h2|h3|legend|dt|Button|Checkbox)$/.test(tag)
      )
        add(textOf(node.parent))
    }
    // A table's columns, and the choices of a control.
    if (ts.isObjectLiteralExpression(node)) {
      const property = (name: string) => {
        const found = node.properties.find(
          (one): one is ts.PropertyAssignment =>
            ts.isPropertyAssignment(one) && one.name.getText() === name,
        )
        return textOf(found?.initializer)
      }
      add(property("header"))
      // Not what is passed to a call, which is a toast.
      if (!ts.isCallExpression(node.parent))
        add(property("title"), property("description"))
      if (property("value") ?? property("id"))
        add(property("label"), property("description"))
    }
    ts.forEachChild(node, visit)
  }
  visit(file)
  return found
}

function importsOf(source: string): string[] {
  const file = ts.createSourceFile(
    "imports.tsx",
    source,
    ts.ScriptTarget.Latest,
    false,
    ts.ScriptKind.TSX,
  )
  return file.statements.flatMap((one) =>
    ts.isImportDeclaration(one) &&
    !one.importClause?.isTypeOnly &&
    ts.isStringLiteral(one.moduleSpecifier)
      ? [one.moduleSpecifier.text]
      : [],
  )
}

/**
 * Shared parts say nothing of a page: what a page puts in them is its own.
 * Judged below the source root, since the folders above it are anyone's: the
 * image builds in `/app`.
 */
function isPagePart(file: string, sourceRoots: readonly string[]): boolean {
  const root = sourceRoots.find((one) => file.startsWith(`${one}/`))
  return (
    root !== undefined &&
    file.endsWith(".tsx") &&
    !/\/(node_modules|design-system|shared|client|app|routes|firstRun)\//.test(
      file.slice(root.length),
    )
  )
}

type Resolve = (specifier: string, from?: string) => Promise<string | undefined>

/** Every setting on the page that begins at `root`, named once. */
async function settingsFrom(
  root: string,
  resolve: Resolve,
  sourceRoots: readonly string[],
  onRead: (file: string) => void,
): Promise<IndexedSetting[]> {
  const seen = new Set([root])
  const byName = new Map<string, IndexedSetting>()
  // A list that grows as it is walked, so a page's own words come first.
  const files = [root]
  for (const file of files) {
    onRead(file)
    const source = readFileSync(file, "utf8")
    for (const setting of settingsIn(source, file)) {
      const key = setting[0].toLowerCase()
      const known = byName.get(key)
      if (!known || (!known[1] && setting[1])) byName.set(key, setting)
    }
    const next = await Promise.all(
      importsOf(source).map((one) => resolve(one, file)),
    )
    for (const one of next) {
      if (!one || seen.has(one) || !isPagePart(one, sourceRoots)) continue
      seen.add(one)
      files.push(one)
    }
  }
  return [...byName.values()]
}

export async function buildSettingsIndex(
  routeDirectories: readonly string[],
  resolve: Resolve,
  onRead: (file: string) => void = () => {},
): Promise<Record<string, IndexedSetting[]>> {
  // As the resolver writes them: real, and with "/" on every platform.
  const sourceRoots = routeDirectories.map((one) =>
    realpathSync(dirname(one)).replaceAll("\\", "/"),
  )
  const roots: [string, string][] = []
  for (const directory of routeDirectories) {
    for (const name of readdirSync(directory).sort()) {
      if (!/\.tsx$/.test(name) || /\.(test|spec)\./.test(name)) continue
      const file = join(directory, name)
      const declared = /createFileRoute\(\s*"([^"]+)"/.exec(
        readFileSync(file, "utf8"),
      )?.[1]
      // One record's page has no row, so the search cannot open it.
      if (!declared || declared.includes("$")) continue
      const path = declared.replace(/(.)\/$/, "$1")
      if (SETTINGS_ROUTE.test(path)) roots.push([path, file])
    }
  }
  for (const [key, specifier] of Object.entries(TABS)) {
    const file = await resolve(specifier)
    if (!file) throw new Error(`settings index: no module at ${specifier}`)
    roots.push([key, file])
  }
  const index: Record<string, IndexedSetting[]> = {}
  for (const [key, file] of roots) {
    const settings = await settingsFrom(
      file,
      resolve,
      sourceRoots,
      onRead,
    )
    if (settings.length > 0) index[key] = [...(index[key] ?? []), ...settings]
  }
  return index
}

export function settingsIndex({
  routeDirectories,
}: {
  /** Absolute paths of the route directories the build composes. */
  routeDirectories: readonly string[]
}): Plugin {
  const isIndex = (id: string) =>
    id.split("?")[0].endsWith("/src/app/nav/settingsIndex.ts")
  const read = new Set<string>()
  const routes = routeDirectories.map((one) => one.replaceAll("\\", "/"))
  return {
    name: "otari-settings-index",
    async load(id) {
      if (!isIndex(id)) return
      const index = await buildSettingsIndex(
        routeDirectories,
        async (specifier, from) =>
          (await this.resolve(specifier, from))?.id.split("?")[0],
        (file) => {
          read.add(file)
          this.addWatchFile(file)
        },
      )
      return `export const SETTINGS_INDEX = ${JSON.stringify(index)}`
    },
    // Read again on the next page load. The dev server does not do this for
    // `addWatchFile`, and an update pushed here would remount the shell on
    // every edit to a settings page.
    hotUpdate({ file }) {
      if (!read.has(file) && !routes.some((one) => file.startsWith(`${one}/`)))
        return
      const { moduleGraph } = this.environment
      for (const [id, module] of moduleGraph.idToModuleMap)
        if (isIndex(id)) moduleGraph.invalidateModule(module)
    },
  }
}
