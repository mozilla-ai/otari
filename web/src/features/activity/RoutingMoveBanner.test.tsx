import { screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useRequestGroups } from "@/shared/api/usage"
import { entry, listRequested, mockApi, renderPage } from "@/tests/activity"
import { flushRouter } from "@/tests/router"
import { ActivityPage } from "./ActivityPage"
import { RoutingMoveBanner } from "./RoutingMoveBanner"

afterEach(() => {
  vi.restoreAllMocks()
})

const served = entry({
  id: "b",
  request_group_id: "grp-9",
  policy_name: "deepseek/deepseek-v3.2",
  provider: "fireworks",
  model: "deepseek-v3.2",
  status: "success",
  attempt_position: 2,
  attempt_count: 2,
  cost: 0.0167,
  first_choice_cost: 0.0076,
  routing_move: "fallback",
  routing_plan: {
    first_choice: "deepseek:deepseek-v3.2",
    same_model: true,
    pinned: false,
  },
})

const failed = entry({
  id: "a",
  request_group_id: "grp-9",
  provider: "deepseek",
  model: "deepseek-v3.2",
  status: "absorbed",
  status_code: 503,
  error_message: "DeepSeek unavailable",
  attempt_position: 1,
  latency_ms: 30_000,
  cost: null,
  timestamp: "2026-12-17T13:46:32.000Z",
})

function LookupStatus() {
  return <p>lookup: {useRequestGroups(["grp-9"]).status}</p>
}

describe("RoutingMoveBanner", () => {
  it("keeps the failed attempt open when its time window changes", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({
      rows: [served, failed],
      groupRows: [failed, served],
    })
    renderPage(<ActivityPage />, "/requests?request=b")
    await listRequested(calls)
    await user.click(
      await screen.findByRole("link", { name: "See DeepSeek's attempt" }),
    )
    await flushRouter()
    expect(await screen.findByText("DeepSeek unavailable")).toBeInTheDocument()
    expect(
      screen.queryByRole("link", { name: "See DeepSeek's attempt" }),
    ).toBeNull()
  })

  it("says what failed and links to that attempt's row", async () => {
    mockApi({ groupRows: [failed, served] })
    renderPage(<RoutingMoveBanner entry={served} />)
    await flushRouter()

    expect(
      await screen.findByText("DeepSeek failed, so Fireworks AI answered"),
    ).toBeInTheDocument()
    const link = await screen.findByRole("link", {
      name: "See DeepSeek's attempt",
    })
    expect(
      screen.getByText(/^DeepSeek returned HTTP 503 after 30\.00 s\./),
    ).toBeInTheDocument()
    const href = new URL(link.getAttribute("href") ?? "", "http://localhost")
    expect(href.pathname).toBe("/requests")
    expect(href.searchParams.get("request")).toBe("a")
    expect(href.searchParams.get("start_date")).toBe("2026-12-17T13:45:32.000Z")
  })

  it("avoids blaming the first provider and keeps prices, with no link, when the lookup fails", async () => {
    const { mock } = mockApi({ groupRows: [] })
    mock.mockImplementation(async () => new Response("boom", { status: 500 }))
    renderPage(
      <>
        <RoutingMoveBanner entry={served} />
        <LookupStatus />
      </>,
    )
    await flushRouter()
    expect(
      screen.getByText("Fireworks AI answered after routing moved on"),
    ).toBeInTheDocument()
    await screen.findByText("lookup: error")

    expect(
      screen.getByText("Fireworks AI answered after routing moved on"),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        "It cost $0.017, $0.0091 more than at DeepSeek's rates.",
      ),
    ).toBeInTheDocument()
    expect(screen.queryByRole("link")).not.toBeInTheDocument()
  })

  it("offers no link on a pinned request, which failed nowhere", async () => {
    mockApi({ groupRows: [failed, served] })
    renderPage(
      <>
        <RoutingMoveBanner
          entry={{ ...served, routing_move: "pinned", attempt_position: 1 }}
        />
        <LookupStatus />
      </>,
    )
    await flushRouter()
    await screen.findByText("lookup: success")

    expect(screen.getByText("Stayed on Fireworks AI")).toBeInTheDocument()
    expect(screen.queryByRole("link")).not.toBeInTheDocument()
  })

  it("renders nothing on a request that stayed on its first choice", async () => {
    mockApi({ groupRows: [served] })
    renderPage(<RoutingMoveBanner entry={{ ...served, routing_move: null }} />)
    await flushRouter()

    expect(screen.queryByText(/Fireworks AI/)).not.toBeInTheDocument()
  })
})
