// The shapes the Playground's own state is written in, which are not the wire's.
//
// A panel is what one model is saying in one column, and a turn is what it said
// plus what it cost. Neither is a generated type: the wire carries a completion
// and a usage chunk, and this is the conversation assembled out of them, which
// is the page's own model of what is on screen.

/** Tokens, cost and timing for one finished assistant turn. */
export interface TurnUsage {
  promptTokens: number
  completionTokens: number
  /** Cached input tokens, a subset of `promptTokens`, billed at the cache rate. */
  cachedTokens: number
  /** What the gateway billed. Undefined when the deployment prices nothing for this model. */
  costUsd: number | undefined
  /** The part of `costUsd` that is tool charges, when the gateway reported one. */
  toolCostUsd?: number | undefined
  totalMs: number
  /** Time to the first visible token. Undefined if nothing streamed. */
  ttftMs: number | undefined
  tokensPerSecond: number | undefined
}

/** A file a question sends, uploaded before the question was. */
export interface ChatAttachment {
  fileId: string
  filename: string
  bytes: number
}

/** A tool the gateway ran while answering, with its result once it has one. */
export interface ToolCall {
  /** Joins a call to its result. Empty when the model sent none. */
  id: string
  name: string
  /** The arguments the model sent, as the JSON text it streamed. */
  arguments: string
  /** Undefined while the call is still running. */
  result?: string
  isError: boolean
  /** The gateway sent a preview of a result longer than it forwards. */
  isTruncated: boolean
}

export interface ChatTurn {
  role: "user" | "assistant"
  content: string
  /** Tools the gateway ran for this reply, in the order they were called. */
  toolCalls?: ToolCall[]
  /** The files a question sends with its text. */
  attachments?: ChatAttachment[]
  /** Chain-of-thought, from a model that streams it in a field of its own. */
  reasoning?: string
  /** Present once an assistant turn has finished and reported its usage. */
  usage?: TurnUsage
  /** Set instead of `usage` when the turn ended in a refusal or a fault. */
  error?: TurnError
}

/** Why a turn failed, with what the gateway said when it refused the request. */
export interface TurnError {
  message: string
  /** The HTTP status of a refusal; undefined for a fault mid-stream or no response, which have none. */
  status?: number
  /** The refusal's error `code` (`insufficient_funds`, say), or "" without one. */
  code: string
}

export interface PanelState {
  /** The `instance:model` selector, or "" before one is chosen. */
  model: string
  turns: ChatTurn[]
  /** True before the first token, which is what the pending indicator reads. */
  isAwaitingFirstToken: boolean
  /** True for the whole request, including while tokens are still arriving. */
  isStreaming: boolean
  /**
   * The id every request of this panel's conversation sends as
   * `Otari-Conversation-Id`, so the gateway groups them into one session.
   * Unset until the first send; clearing the turns clears it too.
   */
  sessionId?: string
}

export const EMPTY_PANEL: PanelState = {
  model: "",
  turns: [],
  isAwaitingFirstToken: false,
  isStreaming: false,
}
