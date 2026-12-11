import { useCallback, useMemo, useState } from "react"

import type { PlaygroundTools } from "@/client"
import type { ToolSelection } from "@/shared/api/playground"

/** Keep the selected MCP IDs that the workspace offers. */
export function keepAttachableMcpIds(
  selected: string[],
  attachable: ReadonlySet<string>,
): string[] {
  const next = selected.filter((id) => attachable.has(id))
  return next.length === selected.length ? selected : next
}

/** The MCP servers a message may attach: on for the workspace, and signed in where the server needs it. */
function attachableMcpIds(tools: PlaygroundTools): Set<string> {
  return new Set(
    tools.mcp_servers
      // One the caller is not signed in to would refuse the message.
      .filter((server) => server.enabled && !server.sign_in_required)
      .map((server) => server.id),
  )
}

export interface RawToolSelection {
  isWebSearchOn: boolean
  isWebFetchOn: boolean
  isCodeExecutionOn: boolean
  selectedMcpIds: string[]
}

/** Narrow raw user tool toggles against a concrete `PlaygroundTools` answer. */
export function resolveToolSelection(
  raw: RawToolSelection,
  tools: PlaygroundTools | undefined,
): ToolSelection {
  const mcpServerIds = tools
    ? keepAttachableMcpIds(raw.selectedMcpIds, attachableMcpIds(tools))
    : []
  return {
    isWebSearchOn: raw.isWebSearchOn && (tools?.web_search.enabled ?? false),
    isWebFetchOn: raw.isWebFetchOn && (tools?.web_fetch.enabled ?? false),
    isCodeExecutionOn:
      raw.isCodeExecutionOn && (tools?.code_execution.enabled ?? false),
    mcpServerIds,
  }
}

/** True when at least one raw toggle or MCP server is selected by the user. */
export function hasRawSelectedTools(raw: RawToolSelection): boolean {
  return (
    raw.isWebSearchOn ||
    raw.isWebFetchOn ||
    raw.isCodeExecutionOn ||
    raw.selectedMcpIds.length > 0
  )
}

/** True when at least one tool or MCP server is active in a resolved selection. */
export function hasSelectedTools(selection: ToolSelection): boolean {
  return (
    selection.isWebSearchOn ||
    selection.isWebFetchOn ||
    selection.isCodeExecutionOn ||
    selection.mcpServerIds.length > 0
  )
}

export interface PlaygroundToolSelection {
  isWebSearchOn: boolean
  isWebFetchOn: boolean
  isCodeExecutionOn: boolean
  selectedMcpIds: string[]
  toggleWebSearch: (isOn: boolean) => void
  toggleWebFetch: (isOn: boolean) => void
  toggleCodeExecution: (isOn: boolean) => void
  toggleMcpServer: (id: string, isOn: boolean) => void
  selection: ToolSelection
  rawSelection: RawToolSelection
}

export function usePlaygroundToolSelection(
  tools: PlaygroundTools | undefined,
): PlaygroundToolSelection {
  const [isWebSearchOn, setWebSearchOn] = useState(false)
  const [isWebFetchOn, setWebFetchOn] = useState(false)
  const [isCodeExecutionOn, setCodeExecutionOn] = useState(false)
  const [selectedMcpIds, setSelectedMcpIds] = useState<string[]>([])

  const toggleWebSearch = useCallback((isOn: boolean) => {
    setWebSearchOn(isOn)
  }, [])

  const toggleWebFetch = useCallback((isOn: boolean) => {
    setWebFetchOn(isOn)
  }, [])

  const toggleCodeExecution = useCallback((isOn: boolean) => {
    setCodeExecutionOn(isOn)
  }, [])

  const toggleMcpServer = useCallback((id: string, isOn: boolean) => {
    setSelectedMcpIds((prev) => {
      if (!isOn) return prev.filter((existing) => existing !== id)
      return prev.includes(id) ? prev : [...prev, id]
    })
  }, [])

  // Keep the user's choices when a workspace's availability changes.
  const rawSelection = useMemo<RawToolSelection>(
    () => ({
      isWebSearchOn,
      isWebFetchOn,
      isCodeExecutionOn,
      selectedMcpIds,
    }),
    [isWebSearchOn, isWebFetchOn, isCodeExecutionOn, selectedMcpIds],
  )
  const selection = useMemo<ToolSelection>(
    () => resolveToolSelection(rawSelection, tools),
    [rawSelection, tools],
  )

  return {
    isWebSearchOn: selection.isWebSearchOn,
    isWebFetchOn: selection.isWebFetchOn,
    isCodeExecutionOn: selection.isCodeExecutionOn,
    selectedMcpIds: selection.mcpServerIds,
    toggleWebSearch,
    toggleWebFetch,
    toggleCodeExecution,
    toggleMcpServer,
    selection,
    rawSelection,
  }
}
