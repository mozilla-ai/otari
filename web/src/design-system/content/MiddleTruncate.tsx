import type { ClipboardEvent } from "react"

export type MiddleTruncateKind = "file" | "id"

// Characters a tail may start just after, so it begins on a whole word of the id.
const BOUNDARY = /[-/:.]/
const ID_TAIL = 14
const ID_TAIL_MIN = 4
const STEM_TAIL = 8
const HEAD_MIN = 3
const EXTENSION = /(\.tar)?\.[a-z0-9]{1,5}$/i

const segmenter =
  typeof Intl.Segmenter === "function"
    ? new Intl.Segmenter("en-US", { granularity: "grapheme" })
    : null

/** The nearest grapheme boundary at or before `index`, so a cut never splits an emoji or a combining sequence. */
function snapToGrapheme(text: string, index: number): number {
  if (!segmenter) {
    const unit = text.charCodeAt(index)
    return unit >= 0xdc00 && unit <= 0xdfff ? index - 1 : index
  }
  let boundary = 0
  for (const { index: at } of segmenter.segment(text)) {
    if (at > index) break
    boundary = at
  }
  return boundary
}

/**
 * Where to cut `text` so its distinguishing end stays on screen: `head` shrinks
 * with an ellipsis, `tail` never does. Text that fits the tail budget is not split.
 */
export function splitForMiddleTruncate(
  text: string,
  kind: MiddleTruncateKind = "id",
): { head: string; tail: string } {
  const extension = kind === "file" ? EXTENSION.exec(text) : null
  // A leading dot is a hidden file's whole name, not an extension.
  if (extension && extension.index > 0) {
    const start = snapToGrapheme(text, extension.index - STEM_TAIL)
    if (start >= HEAD_MIN)
      return { head: text.slice(0, start), tail: text.slice(start) }
    return { head: text, tail: "" }
  }
  if (text.length <= ID_TAIL) return { head: text, tail: "" }
  const from = text.length - ID_TAIL
  for (let i = from; i <= text.length - ID_TAIL_MIN; i++) {
    if (BOUNDARY.test(text[i - 1] ?? "")) {
      return { head: text.slice(0, i), tail: text.slice(i) }
    }
  }
  const start = snapToGrapheme(text, text.length - ID_TAIL + 2)
  return { head: text.slice(0, start), tail: text.slice(start) }
}

/**
 * An identifier whose end tells it from its neighbors (a file name, a model id),
 * cut in the middle when the lane is too narrow. The full text is the wrapper's
 * `title` and is read once by assistive tech; the two visible halves are hidden
 * from it. Names and prose still truncate at the end.
 */
export function MiddleTruncate({
  text,
  kind = "id",
  className = "",
  title = text,
}: {
  text: string
  kind?: MiddleTruncateKind
  className?: string
  /** The hover text, when something else already says more than `text` does; `null` sets none. */
  title?: string | null
}) {
  const { head, tail } = splitForMiddleTruncate(text, kind)
  const hover = title ?? undefined
  if (!tail) {
    return (
      <span
        title={hover}
        className={`block max-w-full min-w-0 truncate ${className}`}
      >
        {text}
      </span>
    )
  }
  // Chromium serializes two flex items on separate lines, so a selection that
  // stays inside the wrapper is copied without the break (checked in Chromium).
  const copyWithoutBreak = (event: ClipboardEvent<HTMLSpanElement>) => {
    const selection = window.getSelection()
    const wrapper = event.currentTarget
    if (
      !selection?.anchorNode ||
      !wrapper.contains(selection.anchorNode) ||
      !wrapper.contains(selection.focusNode)
    )
      return
    event.clipboardData.setData(
      "text/plain",
      selection.toString().replace("\n", ""),
    )
    event.preventDefault()
  }
  // `whitespace-pre` on both halves keeps a space at the split from collapsing
  // away, so text that fits reads exactly as one string. The head gives way
  // first and stops at 3ch, so an ellipsis always shows; flex-shrink is weighted
  // by base size, so the tail's near-zero factor makes it the last resort and
  // the wrapper never paints past its box.
  return (
    <span
      title={hover}
      onCopy={copyWithoutBreak}
      className={`relative flex max-w-full min-w-0 overflow-hidden ${className}`}
    >
      <span
        aria-hidden
        className="min-w-[3ch] overflow-hidden text-ellipsis whitespace-pre"
      >
        {head}
      </span>
      <span
        aria-hidden
        className="min-w-0 shrink-[0.0001] overflow-hidden whitespace-pre"
      >
        {tail}
      </span>
      {/* Unselectable, so a drag across the halves does not copy the text twice. */}
      <span className="sr-only select-none">{text}</span>
    </span>
  )
}
