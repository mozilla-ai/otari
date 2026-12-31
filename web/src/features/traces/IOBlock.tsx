export type Format = "formatted" | "raw"

// Input or output of a trace or observation. Formatted reads as text, Raw is
// the JSON the record carries. No fill: the section title says which is which.
function tryJson(text: string): unknown {
  const trimmed = text.trim()
  if (!(trimmed.startsWith("{") || trimmed.startsWith("["))) return undefined
  try {
    return JSON.parse(trimmed)
  } catch {
    return undefined
  }
}

/**
 * Whether Formatted draws a value any differently from Raw: JSON kept as a
 * string, a list of messages, or a record with a role or a message. A plain
 * string or number reads the same in both.
 */
export function hasFormattedForm(value: unknown): boolean {
  if (typeof value === "string") return tryJson(value) !== undefined
  if (Array.isArray(value)) return true
  return (
    typeof value === "object" &&
    value !== null &&
    ("role" in value || "message" in value)
  )
}

function isMessage(value: unknown): boolean {
  return typeof value === "object" && value !== null && "role" in value
}

function asMessages(value: unknown): unknown[] | null {
  if (Array.isArray(value)) return value.every(isMessage) ? value : null
  return isMessage(value) ? [value] : null
}

// One chat message: its text as prose, or its JSON when the content is
// structured.
function MessageContent({ message }: { message: unknown }) {
  const content = (message as { content?: unknown }).content
  const embedded = typeof content === "string" ? tryJson(content) : undefined
  if (typeof content === "string" && embedded === undefined) {
    return <p className="text-body whitespace-pre-wrap">{content}</p>
  }
  return (
    <pre className="overflow-x-auto overscroll-x-contain text-mono-caption whitespace-pre-wrap">
      {JSON.stringify(embedded ?? message, null, 2)}
    </pre>
  )
}

export function IOBlock({
  label,
  value,
  format,
}: {
  label: string
  value: unknown
  format: Format
}) {
  if (value == null) return null
  // A string that is really JSON reads as an object in Formatted; Raw is as stored.
  const parsed =
    format === "formatted" && typeof value === "string"
      ? tryJson(value)
      : undefined
  if (parsed !== undefined) value = parsed
  const messages = asMessages(value)
  const messageValue =
    value && typeof value === "object" && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : null
  const rawText =
    messageValue &&
    typeof messageValue.message === "string" &&
    Object.keys(messageValue).length === 1
      ? messageValue.message
      : null
  const embedded =
    format === "formatted" && rawText !== null ? tryJson(rawText) : undefined
  if (embedded !== undefined) value = embedded
  const text = embedded !== undefined ? null : rawText
  return (
    <section className="flex flex-col gap-1.5">
      <h3 className="text-overline">{label}</h3>
      {format === "formatted" && messages ? (
        <div className="flex flex-col gap-2">
          {messages.map((message, index) => (
            <div key={index} className="flex flex-col gap-0.5">
              <span className="text-mono-caption text-muted">
                {String((message as { role?: string }).role ?? "message")}
              </span>
              <MessageContent message={message} />
            </div>
          ))}
        </div>
      ) : format === "formatted" && text ? (
        <p className="text-body whitespace-pre-wrap">{text}</p>
      ) : (
        <pre className="overflow-x-auto overscroll-x-contain text-mono-caption whitespace-pre-wrap">
          {JSON.stringify(value, null, 2)}
        </pre>
      )}
    </section>
  )
}
