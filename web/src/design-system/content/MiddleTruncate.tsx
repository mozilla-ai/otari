export type MiddleTruncateKind = "file" | "id"

// Characters a tail may start just after, so it begins on a whole word of the id.
const BOUNDARY = /[-/:.]/
const ID_TAIL = 14
const ID_TAIL_MIN = 4
const STEM_TAIL = 8
const EXTENSION = /(\.tar)?\.[a-z0-9]{1,5}$/i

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
    const start = extension.index - STEM_TAIL
    if (start > 0)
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
  const start = text.length - ID_TAIL + 2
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
  /** The hover text, when something else already says more than `text` does. */
  title?: string
}) {
  const { head, tail } = splitForMiddleTruncate(text, kind)
  if (!tail) {
    return (
      <span
        title={title}
        className={`block max-w-full min-w-0 truncate ${className}`}
      >
        {text}
      </span>
    )
  }
  // `whitespace-pre` on both halves keeps a space at the split from collapsing
  // away, so text that fits reads exactly as one string. The head gives way
  // first and stops at 3ch, so an ellipsis always shows; flex-shrink is weighted
  // by base size, so the tail's near-zero factor makes it the last resort and
  // the wrapper never paints past its box.
  return (
    <span
      title={title}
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
