import type { TraceActivityTools } from "@/client"
import { formatCount } from "@/shared/helpers/format"

type Tool = TraceActivityTools["tools"][number]

/** One of what a tool does, and several. */
type Noun = readonly [one: string, many: string]

const noun = (one: string, many = `${one}s`): Noun => [one, many]

const READ = noun("read")
const SEARCH = noun("search", "searches")
const PLAN = noun("plan update")
const EDIT = noun("edit")
const COMMAND = noun("command")
const SKILL = noun("skill")
const LOOKUP = noun("tool lookup")
const HELPER = noun("agent started", "agents started")
const WEB = noun("web page")
const WEB_SEARCH = noun("web search", "web searches")
const PULL_REQUEST = noun("pull request")
const OTHER = noun("other action")

const BY_TOOL = new Map<string, Noun>([
  ["read", READ],
  ["view_image", READ],
  ["grep", SEARCH],
  ["glob", SEARCH],
  ["ls", SEARCH],
  ["edit", EDIT],
  ["write", EDIT],
  ["multiedit", EDIT],
  ["notebookedit", EDIT],
  ["apply_patch", EDIT],
  ["bash", COMMAND],
  ["shell", COMMAND],
  ["exec", COMMAND],
  ["exec_command", COMMAND],
  ["slashcommand", COMMAND],
  ["task", HELPER],
  ["agent", HELPER],
  ["spawn_agent", HELPER],
  ["skill", SKILL],
  ["toolsearch", LOOKUP],
  ["todowrite", PLAN],
  ["taskcreate", PLAN],
  ["taskupdate", PLAN],
  ["update_plan", PLAN],
  ["exitplanmode", PLAN],
  ["webfetch", WEB],
  ["websearch", WEB_SEARCH],
  ["web_search", WEB_SEARCH],
])

const SERVER_NAMES = new Map([
  ["github", "GitHub"],
  ["gitlab", "GitLab"],
  ["hugging_face", "Hugging Face"],
])

/** What Claude puts before the name of a server connected in its settings. */
const CONNECTED = /^claude_ai_/
/** A server its client knows by number only. */
const NUMBERED = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/

function serverName(server: string): string {
  const id = server.replace(CONNECTED, "")
  if (NUMBERED.test(id)) return "MCP"
  return (
    SERVER_NAMES.get(id.toLowerCase()) ??
    id.replaceAll(/[-_]/g, " ").replace(/^./, (first) => first.toUpperCase())
  )
}

export function nounOf({ name, server }: Tool): Noun {
  const known = BY_TOOL.get(name.toLowerCase())
  if (known) return known
  if (!server) return OTHER
  if (name.split("__").at(-1) === "create_pull_request") return PULL_REQUEST
  return noun(`${serverName(server)} call`)
}

/** How early each is said: what a person would look for comes first, and looking up a tool last. */
const RANK = new Map([
  [PULL_REQUEST[0], 2],
  [EDIT[0], 1],
  [LOOKUP[0], -1],
])

/** As many as a row has room for. */
const FEW = 3

/** "1 pull request, 14 edits, 212 commands": what was done in a few words, or empty where no tool ran. */
export function briefly(tools: Tool[], counts: Map<number, number>): string {
  const byNoun = new Map<string, { count: number; many: string }>()
  for (const [tool, count] of counts) {
    const [one, many] = nounOf(tools[tool])
    const known = byNoun.get(one)
    byNoun.set(one, { count: (known?.count ?? 0) + count, many })
  }
  const rankOf = (one: string) => RANK.get(one) ?? 0
  return [...byNoun]
    .sort(([a, { count: x }], [b, { count: y }]) =>
      rankOf(a) === rankOf(b) ? y - x : rankOf(b) - rankOf(a),
    )
    .slice(0, FEW)
    .map(
      ([one, { count, many }]) =>
        `${formatCount(count)} ${count === 1 ? one : many}`,
    )
    .join(", ")
}
