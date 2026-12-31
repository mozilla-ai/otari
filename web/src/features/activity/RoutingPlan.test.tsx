import { screen, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { entry, mockApi, renderPage } from "@/tests/activity"
import { flushRouter } from "@/tests/router"
import { RoutingPlan } from "./RoutingPlan"

afterEach(() => {
  vi.restoreAllMocks()
})

const failed = entry({
  id: "a",
  request_group_id: "grp-1",
  policy_name: "cheap-first",
  status: "absorbed",
  status_code: 429,
  attempt_position: 1,
  attempt_count: 2,
  selection_reason: "default",
  model: "gpt-4o-mini",
  cost: null,
})

const served = entry({
  id: "b",
  request_group_id: "grp-1",
  policy_name: "cheap-first",
  status: "success",
  attempt_position: 2,
  attempt_count: 2,
  selection_reason: "on_failure",
  model: "gpt-4o",
  latency_ms: 1_200,
  cost: 0.02,
})

function planTable() {
  return screen.getByRole("table", {
    name: "Routing plan for cheap-first",
  })
}

describe("RoutingPlan", () => {
  it("reassembles the whole plan from the group, in attempt order", async () => {
    mockApi({ groupRows: [served, failed] })
    renderPage(<RoutingPlan entry={failed} />)
    await flushRouter()

    expect(
      await screen.findByText("Served by attempt 2 of 2: openai:gpt-4o"),
    ).toBeInTheDocument()
    const rows = within(planTable()).getAllByRole("row").slice(1)
    expect(
      rows.map((row) => within(row).getAllByRole("cell")[0].textContent),
    ).toEqual(["1", "2"])
    expect(
      within(rows[0]).getByText("failed 429, fell back"),
    ).toBeInTheDocument()
    expect(within(rows[1]).getByText("served the request")).toBeInTheDocument()
  })

  it("keeps a horizontal swipe past the table's edge inside it", async () => {
    mockApi({ groupRows: [served, failed] })
    renderPage(<RoutingPlan entry={failed} />)
    await flushRouter()

    await screen.findByText("Served by attempt 2 of 2: openai:gpt-4o")
    // jsdom lays nothing out, so the class on the table's own container is the
    // only reachable expression of "this table scrolls sideways and stops at its
    // edge" rather than chaining a swipe into browser history.
    expect(planTable().parentElement).toHaveClass("overscroll-x-contain")
  })

  it("marks which attempt the open row is", async () => {
    mockApi({ groupRows: [served, failed] })
    renderPage(<RoutingPlan entry={failed} />)
    await flushRouter()

    // Await the assembled plan, not the table: the fallback table renders the
    // single row it was handed while the group lookup is still in flight.
    await screen.findByText("Served by attempt 2 of 2: openai:gpt-4o")
    const rows = within(planTable()).getAllByRole("row").slice(1)
    expect(within(rows[0]).getByText("this row")).toBeInTheDocument()
    expect(within(rows[1]).queryByText("this row")).not.toBeInTheDocument()
  })

  it("cuts a long target short, with the whole of it in the title", async () => {
    const target =
      "ft:gpt-4o-mini-2024-07-18:northwind-industries:customer-support-v12:9f8e7d6c"
    mockApi({ groupRows: [{ ...served, model: target }, failed] })
    renderPage(<RoutingPlan entry={failed} />)
    await flushRouter()

    await screen.findByText(`Served by attempt 2 of 2: openai:${target}`)
    const cell = within(planTable()).getByTitle(`openai:${target}`)
    expect(cell).toHaveClass("truncate")
  })

  it("says an attempt was interrupted when its stream was cut off", async () => {
    // A stream that ends without final usage settles as incomplete, which is
    // an outcome: the request did reach that candidate.
    const cutOff = entry({
      ...served,
      id: "b",
      status: "incomplete",
      latency_ms: 900,
      cost: 0,
    })
    mockApi({ groupRows: [cutOff] })
    renderPage(<RoutingPlan entry={cutOff} />)
    await flushRouter()

    expect(
      await screen.findByText(
        /^Attempt \d+ of \d+ was interrupted: openai:gpt-4o$/,
      ),
    ).toBeInTheDocument()
    expect(
      screen.queryByText("This request has no outcome row yet."),
    ).not.toBeInTheDocument()
    const rows = within(planTable()).getAllByRole("row").slice(1)
    expect(
      within(rows[0] as HTMLElement).getByText("interrupted"),
    ).toBeInTheDocument()
  })

  it("says the request ended in an error when no candidate served", async () => {
    const terminal = entry({
      ...served,
      id: "b",
      status: "error",
      status_code: 500,
    })
    mockApi({ groupRows: [failed, terminal] })
    renderPage(<RoutingPlan entry={failed} />)
    await flushRouter()

    expect(
      await screen.findByText("No candidate served this request."),
    ).toBeInTheDocument()
  })

  it("narrates the row itself rather than flashing empty while the lookup runs", async () => {
    mockApi({ groupRows: [] })
    renderPage(<RoutingPlan entry={failed} />)
    await flushRouter()

    expect(
      screen.getByText("Loading the rest of this request's attempts…"),
    ).toBeInTheDocument()
    // The row it was given, so the section is never blank.
    expect(
      within(planTable()).getByText("openai:gpt-4o-mini"),
    ).toBeInTheDocument()
  })

  it("says so for a row that carries no group to look up", async () => {
    mockApi()
    renderPage(
      <RoutingPlan entry={entry({ ...failed, request_group_id: null })} />,
    )
    await flushRouter()

    expect(
      screen.getByText(
        "This row carries no request group, so its other attempts cannot be found.",
      ),
    ).toBeInTheDocument()
  })

  it("lists the candidates that never became attempts", async () => {
    mockApi({ groupRows: [failed, served] })
    renderPage(
      <RoutingPlan
        entry={entry({
          ...failed,
          routing_plan: {
            same_model: false,
            pinned: false,
            dropped: [
              {
                selector: "openai:gpt-5",
                reason: "not_allowed",
                detail: "is not in allowed_models for this caller",
              },
            ],
          },
        })}
      />,
    )
    await flushRouter()

    expect(await screen.findByText("Left out")).toBeInTheDocument()
    expect(screen.getByText("openai:gpt-5")).toBeInTheDocument()
    expect(
      screen.getByText(/is not in allowed_models for this caller/),
    ).toBeInTheDocument()
  })

  it("says the router declined and why", async () => {
    mockApi({ groupRows: [failed, served] })
    renderPage(
      <RoutingPlan
        entry={entry({
          ...failed,
          routing_plan: {
            same_model: false,
            pinned: false,
            declined: "caller sent Otari-Router: off",
          },
        })}
      />,
    )
    await flushRouter()

    expect(screen.getByText(/The router did not choose/)).toHaveTextContent(
      "caller sent Otari-Router: off",
    )
  })

  describe("on a ranked plan", () => {
    const rates = {
      deepseek: { input_per_million: 0.28, output_per_million: 0.42 },
      fireworks: { input_per_million: 0.56, output_per_million: 1.68 },
      deepinfra: { input_per_million: 0.6, output_per_million: 1.8 },
    }
    const ranked = entry({
      id: "f-2",
      request_group_id: "grp-r",
      policy_name: "deepseek/deepseek-v3.2",
      provider: "fireworks",
      model: "deepseek-v3.2",
      status: "success",
      attempt_position: 2,
      attempt_count: 3,
      cost: 0.0167,
      first_choice_cost: 0.0076,
      routing_move: "fallback",
      routing_plan: {
        first_choice: "deepseek:deepseek-v3.2",
        first_choice_rates: rates.deepseek,
        same_model: true,
        pinned: false,
        attempts: [
          {
            selector: "deepseek:deepseek-v3.2",
            reason: "first_choice",
            rates: rates.deepseek,
          },
          {
            selector: "fireworks:deepseek-v3.2",
            reason: "ranked",
            rates: rates.fireworks,
          },
          {
            selector: "deepinfra:deepseek-v3.2",
            reason: "ranked",
            rates: null,
          },
        ],
      },
    })
    const firstChoice = entry({
      id: "f-1",
      request_group_id: "grp-r",
      policy_name: "deepseek/deepseek-v3.2",
      provider: "deepseek",
      model: "deepseek-v3.2",
      status: "absorbed",
      status_code: 503,
      attempt_position: 1,
      attempt_count: 3,
      cost: null,
    })
    const rankedTable = () =>
      screen.getByRole("table", {
        name: "Routing plan for deepseek/deepseek-v3.2",
      })
    const cells = (row: HTMLElement) =>
      within(row)
        .getAllByRole("cell")
        .map((cell) => cell.textContent)

    it("lists every ranked offering with its outcome, rates and cost", async () => {
      mockApi({ groupRows: [firstChoice, ranked] })
      renderPage(<RoutingPlan entry={ranked} />)
      await flushRouter()

      await screen.findByText("failed, HTTP 503")
      const [head, ...rows] = within(rankedTable()).getAllByRole("row")
      expect(
        within(head)
          .getAllByRole("columnheader")
          .map((cell) => cell.textContent),
      ).toEqual(["#", "Provider", "Outcome", "Per 1M", "Cost"])
      expect(rows.map(cells)).toEqual([
        ["1", "DeepSeek", "failed, HTTP 503", "$0.28$0.42", "not recorded"],
        ["2", "Fireworks AI", "served", "$0.56$1.68", "$0.017"],
        ["3", "DeepInfra", "not needed", "no price", ""],
      ])
      expect(rows[1]).toHaveClass("bg-primary-subtle")
      expect(screen.queryByText(/^Served by attempt/)).not.toBeInTheDocument()
    })

    it("says why each offering sits where it does when nothing failed", async () => {
      const pinned = entry({
        ...ranked,
        attempt_position: 1,
        routing_move: "pinned",
        cost: 0.0116,
        routing_plan: {
          ...ranked.routing_plan,
          same_model: true,
          pinned: true,
          attempts: [
            {
              selector: "fireworks:deepseek-v3.2",
              reason: "pinned",
              rates: rates.fireworks,
            },
            {
              selector: "deepseek:deepseek-v3.2",
              reason: "behind_pin",
              rates: rates.deepseek,
            },
          ],
        },
      })
      mockApi({ groupRows: [pinned] })
      renderPage(<RoutingPlan entry={pinned} />)
      await flushRouter()

      await screen.findByText("not tried")
      const [head, ...rows] = within(rankedTable()).getAllByRole("row")
      expect(within(head).getByText("Why here")).toBeInTheDocument()
      expect(rows.map(cells)).toEqual([
        [
          "1",
          "Fireworks AI",
          "answered last, kept for its cache",
          "$0.56$1.68",
          "$0.012",
        ],
        [
          "2",
          "DeepSeek",
          "skipped to keep the cache",
          "$0.28$0.42",
          "not tried",
        ],
      ])
    })

    it("names models, and says no price for an unpriced served row, across models", async () => {
      const cross = entry({
        ...ranked,
        provider: "openai",
        model: "gpt-5.1",
        cost: null,
        first_choice_cost: null,
        routing_plan: {
          first_choice: "anthropic:claude-sonnet-4-5",
          same_model: false,
          pinned: false,
          attempts: [
            { selector: "anthropic:claude-sonnet-4-5", reason: null },
            { selector: "openai:gpt-5.1", reason: null },
          ],
        },
      })
      const sonnet = entry({
        ...firstChoice,
        provider: "anthropic",
        model: "claude-sonnet-4-5",
        status_code: 529,
      })
      mockApi({ groupRows: [sonnet, cross] })
      renderPage(<RoutingPlan entry={cross} />)
      await flushRouter()

      await screen.findByText("failed, HTTP 529")
      const [head, ...rows] = within(rankedTable()).getAllByRole("row")
      expect(within(head).getByText("Model")).toBeInTheDocument()
      expect(cells(rows[1])).toEqual([
        "2",
        "gpt-5.1",
        "served",
        "no price",
        "no price",
      ])
    })

    it("keeps the Outcome lane on a fallback whose group lookup fails", async () => {
      const { mock } = mockApi({ groupRows: [] })
      mock.mockImplementation(async () => new Response("boom", { status: 500 }))
      renderPage(<RoutingPlan entry={ranked} />)
      await flushRouter()

      expect(
        await screen.findByText(
          "Could not load this request's other attempts.",
        ),
      ).toBeInTheDocument()
      expect(
        within(rankedTable()).getByRole("columnheader", { name: "Outcome" }),
      ).toBeInTheDocument()
    })

    it("shows a charge retained on an interrupted attempt", async () => {
      const partial = entry({ ...ranked, status: "incomplete", cost: 0.02 })
      mockApi({ groupRows: [firstChoice, partial] })
      renderPage(<RoutingPlan entry={partial} />)
      await flushRouter()
      expect(await screen.findByText("interrupted")).toBeInTheDocument()
      expect(within(rankedTable()).getByText("$0.020")).toBeInTheDocument()
    })

    it("reads the plan off the served row when the first choice's row is open", async () => {
      mockApi({ groupRows: [firstChoice, ranked] })
      renderPage(<RoutingPlan entry={firstChoice} />)
      await flushRouter()

      await screen.findByText("served")
      const rows = within(rankedTable()).getAllByRole("row").slice(1)
      expect(cells(rows[0])).toEqual([
        "1",
        "DeepSeekthis row",
        "failed, HTTP 503",
        "$0.28$0.42",
        "not recorded",
      ])
    })

    it("keeps the attempt table when a row is missing from the ranked plan", async () => {
      const stray = entry({
        ...firstChoice,
        id: "f-0",
        provider: "novita",
      })
      mockApi({ groupRows: [stray, ranked] })
      renderPage(<RoutingPlan entry={ranked} />)
      await flushRouter()

      expect(
        await screen.findByText(
          "Served by attempt 2 of 3: fireworks:deepseek-v3.2",
        ),
      ).toBeInTheDocument()
      expect(screen.getByText("Selected as")).toBeInTheDocument()
    })
  })
})
