import { useEffect, useRef } from "react"

import { Dot } from "@/design-system/indicators/Dot"

import type { TranscriptEntry } from "./sessionEvents"

const TOOL_DOTS = {
  running: "bg-accent",
  done: "bg-success",
  failed: "bg-danger",
} as const

/**
 * A session's conversation. Agent text and tool summaries are untrusted, so
 * they render as plain text and never as markup.
 */
export function Transcript({
  entries,
}: {
  entries: readonly TranscriptEntry[]
}) {
  const end = useFollowLatest(entries)
  return (
    <div>
      {entries.length === 0 ? (
        <p className="text-sm text-muted">
          Nothing has happened in this session yet.
        </p>
      ) : (
        <ol aria-label="Transcript" className="flex flex-col gap-4">
          {entries.map((entry) => (
            <li key={entry.key}>
              <Entry entry={entry} />
            </li>
          ))}
        </ol>
      )}
      <div aria-hidden ref={end} />
    </div>
  )
}

// How close to the bottom, in pixels, still counts as reading the latest.
const PINNED_WITHIN_PX = 80

/**
 * Keeps the newest text in view while the reader is at the bottom of the
 * page, and leaves them where they are once they scroll up to read back. The
 * page scrolls inside the shell's `main`, not the window.
 */
function useFollowLatest(entries: readonly TranscriptEntry[]) {
  const end = useRef<HTMLDivElement>(null)
  const isPinned = useRef(true)
  const last = entries.at(-1)
  const lastLength = last && "text" in last ? last.text.length : 0

  useEffect(() => {
    const scroller = end.current?.closest("main")
    if (!scroller) return
    const onScroll = () => {
      const distance =
        scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight
      isPinned.current = distance <= PINNED_WITHIN_PX
    }
    scroller.addEventListener("scroll", onScroll, { passive: true })
    return () => scroller.removeEventListener("scroll", onScroll)
  }, [])

  // biome-ignore lint/correctness/useExhaustiveDependencies: runs when the transcript grows, which these two measure
  useEffect(() => {
    if (isPinned.current) end.current?.scrollIntoView({ block: "end" })
  }, [entries.length, lastLength])

  return end
}

function Entry({ entry }: { entry: TranscriptEntry }) {
  switch (entry.kind) {
    case "prompt":
      return (
        <div className="ml-auto w-fit max-w-[85%] rounded-lg bg-surface-alt px-4 py-2">
          <span className="sr-only">You: </span>
          <p className="whitespace-pre-wrap break-words">{entry.text}</p>
        </div>
      )
    case "reply":
      return (
        <p
          className="whitespace-pre-wrap break-words"
          aria-busy={entry.isStreaming}
        >
          {entry.text}
        </p>
      )
    case "tool":
      return (
        <p className="flex items-center gap-2 text-mono-caption text-muted">
          <Dot className={TOOL_DOTS[entry.status]} />
          <span className="break-all">
            {entry.summary ? `${entry.tool} ${entry.summary}` : entry.tool}
          </span>
          {entry.status === "failed" ? (
            <span className="text-danger">failed</span>
          ) : null}
        </p>
      )
    case "note":
      return (
        <p
          className={`text-caption ${entry.isFailure ? "text-danger" : "text-muted"}`}
        >
          {entry.text}
        </p>
      )
  }
}
