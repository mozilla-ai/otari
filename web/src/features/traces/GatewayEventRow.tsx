import { Chip } from "@/design-system/indicators/Chip"
import { formatClockTime } from "@/shared/helpers/format"

import { EventRates } from "./EventRates"
import { ExtraCost } from "./ExtraCost"
import type { GatewayEvent } from "./gateway"

// The whole row is the link's hit area, so a click anywhere or Enter on the
// focused row opens the request it names.
export function GatewayEventRow({
  event,
  isCompact,
  onSelect,
}: {
  event: GatewayEvent
  isCompact: boolean
  onSelect: (spanId: string) => void
}) {
  const when = event.at ? formatClockTime(Date.parse(event.at)) : null
  const link = event.requests
    ? `${isCompact ? "" : "Open "}${event.requests}`
    : null
  return (
    <button
      type="button"
      onClick={() => onSelect(event.spanId)}
      className="group otari-gutter flex min-h-11 w-full items-start gap-3 py-3 text-left outline-none hover:bg-surface-alt focus-visible:otari-focus-ring max-sm:flex-col max-sm:gap-1.5"
    >
      <span className="flex w-24 shrink-0 flex-col items-start gap-1 max-sm:w-auto max-sm:flex-row max-sm:items-center max-sm:gap-2">
        <Chip tone={event.tone}>{event.word}</Chip>
        {when ? (
          <span className="text-mono-caption text-subtle">{when}</span>
        ) : null}
      </span>
      <span className="flex min-w-0 flex-1 flex-col gap-1.5">
        <span className="break-words text-body">{event.title}</span>
        {isCompact ? null : (
          <>
            <span className="text-body text-muted">
              {event.detail}
              {event.extra !== undefined && !event.rates ? (
                <>
                  {" "}
                  <ExtraCost
                    value={event.extra}
                    firstChoice={event.firstChoice ?? null}
                  />{" "}
                  over {event.firstChoice ?? "the first choice"}'s rates.
                </>
              ) : null}
            </span>
            {event.rates ? <EventRates rows={event.rates} /> : null}
            {event.ratesNote ? (
              <span className="text-caption text-subtle">
                {event.ratesNote}
              </span>
            ) : null}
          </>
        )}
        {link ? (
          <span className="text-body text-link underline underline-offset-2 group-hover:text-link-hover">
            {link.charAt(0).toUpperCase() + link.slice(1)}
          </span>
        ) : null}
      </span>
      {isCompact && event.extra !== undefined ? (
        <ExtraCost
          value={event.extra}
          firstChoice={event.firstChoice ?? null}
          className="shrink-0 pt-0.5"
        />
      ) : null}
    </button>
  )
}
