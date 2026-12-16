import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"

import { TraceTimelineView } from "./TraceTimelineView"
import type { Observation, Trace } from "./types"

const observation: Observation = {
  id: "obs-1",
  parentObservationId: null,
  type: "SPAN",
  name: "request",
  startMs: 0,
  endMs: 10,
  level: "DEFAULT",
}

function trace(observations: Observation[]): Trace {
  return {
    id: "session-1",
    name: "session-1",
    timestamp: "2026-10-27T10:00:00Z",
    observations,
  }
}

describe("TraceTimelineView", () => {
  it("keeps a horizontal swipe past the timeline's edge inside it", () => {
    render(
      <TraceTimelineView
        trace={trace([observation])}
        selectedId={null}
        onSelect={() => {}}
        collapsed={new Set()}
        query=""
      />,
    )

    // jsdom lays nothing out, so the class on the lane's scroller is the only
    // reachable expression of "a zoomed timeline scrolls sideways and stops at
    // its edge" rather than chaining a swipe into browser history. The toolbar
    // sits directly above that scroller.
    expect(
      screen.getByRole("button", { name: "Zoom in" }).parentElement
        ?.nextElementSibling,
    ).toHaveClass("overscroll-x-contain")
  })
})
