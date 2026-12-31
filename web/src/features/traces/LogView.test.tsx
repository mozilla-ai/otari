import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { LogView } from "./LogView"
import type { Observation, Trace } from "./types"

function trace(observations: Observation[]): Trace {
  return {
    id: "session-1",
    name: "session-1",
    timestamp: "2026-10-27T10:00:00Z",
    observations,
  }
}

describe("LogView", () => {
  it("keeps a horizontal swipe past the log's edge inside it", () => {
    render(
      <LogView
        trace={trace([
          {
            id: "obs-1",
            parentObservationId: null,
            type: "SPAN",
            name: "request",
            startMs: 0,
            endMs: 10,
            level: "DEFAULT",
          },
        ])}
        format="raw"
      />,
    )

    // A lone span keeps the log narrow, so the class is the only reachable
    // expression of "this log scrolls sideways and stops at its edge" rather
    // than chaining a swipe into browser history. Reached from the column
    // header, whose row wraps the spans the log scrolls.
    expect(screen.getByText("Span").parentElement?.parentElement).toHaveClass(
      "overscroll-x-contain",
    )
  })
})

describe("LogView failure marks", () => {
  it("marks a row with the failure its chip names, as the tree does", () => {
    render(
      <LogView
        trace={trace([
          {
            id: "obs-1",
            parentObservationId: null,
            type: "SPAN",
            name: "request",
            startMs: 0,
            endMs: 10,
            level: "DEFAULT",
            chip: { label: "Fell back", tone: "warning" },
          },
        ])}
        format="raw"
      />,
    )

    expect(screen.getByText("Fell back")).toBeInTheDocument()
  })
})
