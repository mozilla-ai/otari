import type { Dispatch, SetStateAction } from "react"
import { useCallback, useEffect, useRef } from "react"

import {
  type StreamUsage,
  streamPlaygroundChat,
  type ToolSelection,
} from "@/shared/api/playground"

import { computeTokensPerSecond } from "../helpers/playgroundCost"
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
    toolsOverride?: ToolSelection,
  ) => Promise<void>
  /** Abort every reply in flight. Safe to call when none is. */
  stop: () => void
  /** Abort only the replies streaming into `setPanel`. */
  stopPanel: (setPanel: SetPanel) => void
}

/**
 * The Playground's streaming engine: one function, used by send and regenerate.
 *
 * It owns the three things a streamed reply needs and a plain mutation cannot
 * give: the fold of each fragment into the right panel, the clock (total
 * latency and time to first token, which only the client can measure), and the
 * abort handle behind the Stop control.
 *
 * **The cost comes from the gateway's own usage chunk, not from a second call.**
 * otari.ai's original priced a reply by POSTing the token counts back to a
 * `/chat/completions/cost` endpoint, which is gone with the rest of that
 * backend (otari-ai#1920). It is not missed: this gateway settles the request
 * itself and the figures the stats line shows are the ones it metered, so
 * asking a second time could only disagree with the row that was actually
 * billed.
 *
 * **One controller per call, keyed to its panel, and not one shared controller.**
 * Comparing sends the same question to both panels at once, so a single
 * controller would have B's stream abort A's the moment it started: the second
 * column would answer and the first would stop mid-sentence. Stop aborts all of
 * them, a column's model change only that column's, and unmount all of them, because leaving a provider
 * call streaming into a setter whose component is gone is a warning at best and
 * a leaked connection at worst.
 *
 * Nothing here cancels a previous request to make room for a new one, and it
 * does not need to: the composer's send is disabled while a reply is in flight
 * and regenerate declines on a streaming panel, so the only way to end one
 * early is Stop.
 */
export function usePlaygroundStream(params: {
  workspaceId: string
  tools: ToolSelection
  capturePrompts: boolean
  onError?: (error: unknown) => void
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
      toolsOverride?: ToolSelection,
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
          costUsd: undefined,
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
          tools: toolsOverride ?? tools,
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
        // An abort is somebody pressing Stop, so the partial reply stays as it
        // is and no failure is reported: they already know why it stopped.
        const wasStopped =
          error instanceof DOMException && error.name === "AbortError"
        setPanel((prev) => ({
          ...prev,
          turns: wasStopped
            ? prev.turns
            : appendErrorTurn(prev.turns, turnError(error)),
          isAwaitingFirstToken: false,
          isStreaming: false,
        }))
        if (!wasStopped) {
          onError?.(error)
        }
      } finally {
        inFlightRef.current.delete(controller)
      }
    },
    [workspaceId, tools, capturePrompts, onError],
  )

  return { streamReply, stop, stopPanel }
}
