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
  if (entries.length === 0) {
    return (
      <p className="text-sm text-muted">
        Nothing has happened in this session yet.
      </p>
    )
  }
  return (
    <ol aria-label="Transcript" className="flex flex-col gap-4">
      {entries.map((entry) => (
        <li key={entry.key}>
          <Entry entry={entry} />
        </li>
      ))}
    </ol>
  )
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
