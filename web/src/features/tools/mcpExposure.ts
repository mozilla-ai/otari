import type { RadioOption } from "@/design-system/forms/RadioGroup"

/** What a server exposes at all, before any access rule: the gateway takes one of the two lists, never both. */
export type McpExposure = "all" | "only" | "except"

export const EXPOSURE_OPTIONS: RadioOption[] = [
  { value: "all", label: "Every tool" },
  {
    value: "only",
    label: "Only the tools I pick",
    description: "Tools the server adds later stay hidden.",
  },
  {
    value: "except",
    label: "Every tool except the ones I pick",
    description: "Tools the server adds later are exposed without review.",
  },
]

export interface McpToolLists {
  allowed_tools: readonly string[] | null
  blocked_tools?: readonly string[] | null
}

export function exposureOf(lists: McpToolLists): McpExposure {
  if (lists.allowed_tools !== null) return "only"
  return lists.blocked_tools?.length ? "except" : "all"
}

export function isToolExposed(lists: McpToolLists, name: string): boolean {
  return (
    (lists.allowed_tools === null || lists.allowed_tools.includes(name)) &&
    !lists.blocked_tools?.includes(name)
  )
}
