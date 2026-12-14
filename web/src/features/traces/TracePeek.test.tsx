import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it } from "vitest"

import { traceDetail, traceSpan, traceSummary } from "@/tests/traceFixtures"
import { toTrace } from "./fromApi"
import { TracePeek } from "./TracePeek"

it("shows provider-run details and unavailable timing without opening private content", async () => {
  const user = userEvent.setup()
  const trace = toTrace(
    traceSummary(),
    traceDetail({
      turns: [],
      spans: [
        traceSpan({
          span_id: "native",
          kind: "tool",
          tool_name: "web_search",
          tool_type: "provider",
          provider: "anthropic",
          outcome: "unknown",
          start_time: null,
          end_time: null,
          duration_ms: null,
          cost: null,
          content_private: true,
          content: {},
          attributes: {
            "otari.tool.executor": "provider",
            "otari.tool.timing_source": "unavailable",
            "otari.tool.ordinal": 0,
          },
        }),
      ],
    }),
  )
  render(<TracePeek trace={trace} initialSpanId="native" onClose={() => {}} />)
  expect(
    screen.getByText("The model invoked web_search, run by its provider."),
  ).toBeInTheDocument()
  expect(screen.getAllByText("provider-run").length).toBeGreaterThan(0)
  expect(screen.queryByText("0 ms")).not.toBeInTheDocument()
  expect(screen.queryByRole("link", { name: /log/i })).not.toBeInTheDocument()
  await user.click(screen.getByRole("button", { name: "Attributes" }))
  expect(screen.getByText("Tool type").nextElementSibling).toHaveTextContent(
    "provider",
  )
  expect(screen.queryByText("Start")).not.toBeInTheDocument()
  expect(screen.getAllByText("Timing unavailable").length).toBeGreaterThan(0)
})
