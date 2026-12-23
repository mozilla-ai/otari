import type { ModelObject } from "@/client"

const CODING =
  /(?:^|[._-])(?:code|coder|codex|codestral|devstral)(?:$|[._-])|^(?:deepseek-v4|glm-5|kimi-k3|minimax-m3|nemotron-3\.5-lightning)(?:$|[._-])/i
const ID = /^[a-zA-Z0-9._:/@+][a-zA-Z0-9._:/@+-]*$/

// IDs reach shell commands and OpenCode's file and environment expansion.
export function isChatModel(row: ModelObject): boolean {
  if (typeof row?.id !== "string") return false
  const { id } = row
  if (
    !ID.test(id) ||
    id === "__proto__" ||
    id === "constructor" ||
    id === "prototype"
  )
    return false
  if (row.private_only) return false
  return row.type == null || row.type === "chat"
}

/** Keep every coding model in catalog order, matching the Otari CLI. */
export function pickCodingModels(models: readonly ModelObject[]): string[] {
  const ids = new Set<string>()
  for (const row of models) {
    if (!isChatModel(row)) continue
    const slash = row.id.lastIndexOf("/")
    const tagged = /^[^:]+:(?:free|latest|[0-9][^:]*)$/i.test(row.id)
    const start = slash >= 0 || tagged ? slash + 1 : row.id.indexOf(":") + 1
    const name = row.id.slice(start).split(":")[0]
    if (name && CODING.test(name)) ids.add(row.id)
  }
  return [...ids]
}
