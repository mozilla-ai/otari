import type { Dispatch, SetStateAction } from "react"
import { useCallback, useEffect, useRef } from "react"

import {
  type StreamUsage,
  streamPlaygroundChat,
  type ToolSelection,
} from "@/shared/api/playground"

import {
  computeTokensPerSecond,
  parseSettledCost,
} from "../helpers/playgroundCost"
import {
  appendErrorTurn,
  appendStreamDelta,
  patchLastAssistantTurn,
  turnError,
  wireMessages,
} from "../helpers/playgroundTurns"
import type {
  ChatTurn,
  PanelState,
  TurnUsage,
} from "../helpers/playgroundTypes"

type SetPanel = Dispatch<SetStateAction<PanelState>>

export interface PlaygroundStream {
  /**
   * Stream a fresh reply onto `turns`, which must end in a question. Without a
   * `sessionId` the panel starts a new session and keeps its id.
   */
  streamReply: (
    setPanel: SetPanel,
    model: string,
    turns: ChatTurn[],
    sessionId?: string,
  ) => Promise<void>
  /** Abort every reply in flight. Safe to call when none is. */
  stop: () => void
  /** Abort only the replies streaming into `setPanel`. */
  stopPanel: (setPanel: SetPanel) => void
}

/**
 * Cost comes from the gateway's usage chunk, so it matches the billed row.
 * One abort controller per call, keyed to its panel: comparing streams to both
 * panels at once, and a shared controller would let B's stream abort A's.
 */
export function usePlaygroundStream(params: {
  workspaceId: string
  tools: ToolSelection
  capturePrompts: boolean
  onError?: (error: unknown, tools: ToolSelection) => void
}): PlaygroundStream {
  const { workspaceId, tools, capturePrompts, onError } = params
  const inFlightRef = useRef(new Map<AbortController, SetPanel>())

  useEffect(() => {
    const inFlight = inFlightRef.current
    return () => {
      inFlight.forEach((_panel, controller) => {
        controller.abort()
      })
      inFlight.clear()
    }
  }, [])

  const stop = useCallback(() => {
    inFlightRef.current.forEach((_panel, controller) => {
      controller.abort()
    })
    inFlightRef.current.clear()
  }, [])

  const stopPanel = useCallback((setPanel: SetPanel) => {
    inFlightRef.current.forEach((panel, controller) => {
      if (panel !== setPanel) return
      controller.abort()
      inFlightRef.current.delete(controller)
    })
  }, [])

  const streamReply = useCallback(
    async (
      setPanel: SetPanel,
      model: string,
      turns: ChatTurn[],
      sessionId?: string,
    ) => {
      const controller = new AbortController()
      inFlightRef.current.set(controller, setPanel)
      const conversationId = sessionId ?? `playground-${crypto.randomUUID()}`

      setPanel((prev) => ({
        ...prev,
        turns,
        sessionId: conversationId,
        isAwaitingFirstToken: true,
        isStreaming: true,
      }))

      const startedAt = performance.now()
      let firstTokenAt: number | undefined

      const recordUsage = (usage: StreamUsage) => {
        const totalMs = performance.now() - startedAt
        const ttftMs =
          firstTokenAt !== undefined ? firstTokenAt - startedAt : undefined
        // Throughput over the decode window only: the time before the first
        // token is prompt processing and queueing, and folding it in reports a
        // rate the model never ran at.
        const generationMs = ttftMs !== undefined ? totalMs - ttftMs : totalMs
        const cachedTokens = usage.prompt_tokens_details?.cached_tokens ?? 0
        const turnUsage: TurnUsage = {
          promptTokens: usage.prompt_tokens,
          completionTokens: usage.completion_tokens,
          cachedTokens,
          costUsd: parseSettledCost(usage.cost_usd),
          toolCostUsd: parseSettledCost(usage.tool_cost_usd),
          totalMs,
          ttftMs,
          tokensPerSecond: computeTokensPerSecond(
            usage.completion_tokens,
            generationMs,
          ),
        }
        setPanel((prev) => ({
          ...prev,
          turns: patchLastAssistantTurn(prev.turns, (last) => ({
            ...last,
            usage: turnUsage,
          })),
        }))
      }

      try {
        await streamPlaygroundChat({
          workspaceId,
          model,
          messages: wireMessages(turns),
          tools,
          capturePrompts,
          conversationId,
          signal: controller.signal,
          onDelta: (delta) => {
            // A tool call is not a token: time to first token stays the time to
            // the first of the answer's own text.
            if (delta.content || delta.reasoning) {
              firstTokenAt ??= performance.now()
            }
            setPanel((prev) => ({
              ...prev,
              turns: appendStreamDelta(prev.turns, delta),
              isAwaitingFirstToken: false,
            }))
          },
          onUsage: recordUsage,
        })
        setPanel((prev) => ({
          ...prev,
          isAwaitingFirstToken: false,
          isStreaming: false,
        }))
      } catch (error) {
        // A stopped request can surface an API error if abort interrupts a
        // refusal body after its HTTP status has already arrived.
        const wasStopped = controller.signal.aborted
        setPanel((prev) => ({
          ...prev,
          turns: wasStopped
            ? prev.turns
            : appendErrorTurn(prev.turns, turnError(error)),
          isAwaitingFirstToken: false,
          isStreaming: false,
        }))
        if (!wasStopped) {
          onError?.(error, tools)
        }
      } finally {
        inFlightRef.current.delete(controller)
      }
    },
    [workspaceId, tools, capturePrompts, onError],
  )

  return { streamReply, stop, stopPanel }
}
