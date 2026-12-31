// Turning what is on screen into what gets stored.
//
// Both builders here drop something on purpose, and that is the reason they are
// functions rather than inline object literals at the call site. A transcript is
// saved without its usage figures, because those describe the request that ran
// rather than the conversation, and a resumed transcript that showed yesterday's
// latency as if it were this session's would be lying. And a comparison is built
// from the *latest exchange only*, not the whole transcript, because a rating is
// a judgment about one question.

import type {
  PlaygroundMessage,
  SavePlaygroundComparisonRequest,
  SavePlaygroundConversationRequest,
} from "@/client"

import { withoutFailedReplies } from "./playgroundTurns"
import type { ChatTurn } from "./playgroundTypes"

/** The longest title kept before it is truncated for the history list. */
const MAX_TITLE_LENGTH = 60

/**
 * A title derived from the first question, truncated so the list stays scannable.
 *
 * Derived rather than asked for: the save is one press, and a dialog demanding a
 * name for something somebody wants to keep is the reason they stop keeping
 * things. "Untitled" only for a transcript with no question in it, which nothing
 * on the page can currently produce.
 */
export function buildConversationTitle(turns: ChatTurn[]): string {
  const firstQuestion =
    turns.find((turn) => turn.role === "user")?.content ?? "Untitled"
  return firstQuestion.length > MAX_TITLE_LENGTH
    ? `${firstQuestion.slice(0, MAX_TITLE_LENGTH)}…`
    : firstQuestion
}

/** The request body that stores one panel's transcript. */
export function buildConversationRequest(params: {
  workspaceId: string
  model: string
  turns: ChatTurn[]
}): SavePlaygroundConversationRequest {
  return {
    workspace_id: params.workspaceId,
    model: params.model,
    title: buildConversationTitle(params.turns),
    // A reply that failed before it said anything records a refusal, not an
    // answer: storing it would show a blank reply after a reload.
    messages: withoutFailedReplies(params.turns).map((turn) => ({
      role: turn.role,
      content: turn.content,
      ...(turn.reasoning === undefined ? {} : { reasoning: turn.reasoning }),
      ...(turn.attachments?.length
        ? {
            attachments: turn.attachments.map((attachment) => ({
              file_id: attachment.fileId,
              filename: attachment.filename,
              bytes: attachment.bytes,
            })),
          }
        : {}),
    })),
  }
}

/** A saved transcript's turns, as the page holds them. */
export function turnsFromSavedMessages(
  messages: PlaygroundMessage[],
): ChatTurn[] {
  return messages.map((message) => ({
    role: message.role === "assistant" ? "assistant" : "user",
    content: message.content,
    reasoning: message.reasoning ?? undefined,
    attachments: message.attachments.length
      ? message.attachments.map((attachment) => ({
          fileId: attachment.file_id,
          filename: attachment.filename,
          bytes: attachment.bytes,
        }))
      : undefined,
  }))
}

export interface RatedExchange {
  question: string
  answerA: string
  answerB: string
}

/**
 * The latest question and both answers to it, or undefined when there is
 * nothing rateable yet.
 *
 * Each panel's own last question is the anchor, and the two must be the same
 * question: a panel whose model changed starts a new transcript while the other
 * keeps its history, so the panels are not always the same number of turns deep
 * and a shared index would find one panel's answer to an earlier question.
 * Each panel's first assistant turn after its own question is its answer.
 * Undefined when either panel has not answered, which is what keeps the rating
 * bar from recording half a comparison.
 */
export function findRatedExchange(
  turnsA: ChatTurn[],
  turnsB: ChatTurn[],
): RatedExchange | undefined {
  const questionIndexA = turnsA.map((turn) => turn.role).lastIndexOf("user")
  const questionIndexB = turnsB.map((turn) => turn.role).lastIndexOf("user")
  if (questionIndexA === -1 || questionIndexB === -1) return undefined
  const question = turnsA[questionIndexA]?.content
  if (question === undefined || turnsB[questionIndexB]?.content !== question) {
    return undefined
  }

  const answerA = turnsA
    .slice(questionIndexA + 1)
    .find((turn) => turn.role === "assistant")?.content
  const answerB = turnsB
    .slice(questionIndexB + 1)
    .find((turn) => turn.role === "assistant")?.content
  if (!answerA || !answerB) return undefined

  return { question, answerA, answerB }
}

/** The request body that records one rated exchange. */
export function buildComparisonRequest(params: {
  workspaceId: string
  modelA: string
  modelB: string
  exchange: RatedExchange
  preference: SavePlaygroundComparisonRequest["preference"]
}): SavePlaygroundComparisonRequest {
  return {
    workspace_id: params.workspaceId,
    user_question: params.exchange.question,
    model_a: params.modelA,
    model_b: params.modelB,
    model_a_answer: params.exchange.answerA,
    model_b_answer: params.exchange.answerB,
    preference: params.preference,
  }
}

/**
 * Toggle one model's pin, returning the next list.
 *
 * A newly pinned model leads, so the Favorites group is ordered most-recent
 * first: somebody pinning a model is about to use it, and putting it at the
 * bottom of a list of fifty defeats the pin.
 */
export function togglePinnedModel(
  pinned: readonly string[],
  modelKey: string,
): string[] {
  if (pinned.includes(modelKey)) {
    return pinned.filter((key) => key !== modelKey)
  }
  return [modelKey, ...pinned]
}
