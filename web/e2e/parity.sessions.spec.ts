import { expect, test } from "@playwright/test"

import type { TraceDetail } from "../src/client"
import { traceDetail, traceSpan } from "../src/tests/traceFixtures"

import { login, nav, pageHeading, tableRows } from "./helpers"
import { PARITY_SESSION } from "./parity-data"

// The gateway records no native search until a provider extractor lands, so this
// one rewrites the session read to inject the spans: it checks the rendering,
// not the server's ordering or orphan filtering.
test.describe("sessions with injected native search", () => {
  // An open session is polled while it runs, and a handler still fetching when
  // its test ends fails the run outside any test.
  test.afterEach(({ page }) => page.unrouteAll({ behavior: "wait" }))

  test("synthetic native search belongs to its exact attempt in tree and timeline", async ({
    page,
  }) => {
    await login(page)
    await page.route(/\/traces\/[^/?]+(?:\?.*)?$/, async (route) => {
      const response = await route.fetch()
      const body = await response.json()
      if (!Array.isArray(body.spans)) {
        await route.fulfill({ response, json: body })
        return
      }
      const detail = body as TraceDetail
      const step = traceSpan({
        span_id: "synthetic-step",
        kind: "step",
        opens_turn: true,
        start_time: detail.summary.started_at,
        end_time: detail.summary.last_activity_at,
      })
      const attempt = traceSpan({
        span_id: "synthetic-attempt",
        parent_span_id: step.span_id,
        kind: "llm",
        model: "native-search-attempt",
        start_time: step.start_time,
        end_time: step.end_time,
      })
      const native = traceSpan({
        span_id: "synthetic-native",
        parent_span_id: attempt.span_id,
        kind: "tool",
        name: "execute_tool",
        tool_name: "web_search",
        tool_type: "provider",
        provider: "anthropic",
        outcome: "unknown",
        start_time: null,
        end_time: null,
        duration_ms: null,
        content_private: true,
        attributes: {
          "otari.tool.executor": "provider",
          "otari.tool.timing_source": "unavailable",
          "otari.tool.ordinal": 0,
        },
      })
      await route.fulfill({
        response,
        json: {
          ...detail,
          spans: [...detail.spans, step, attempt, native],
          turns: [
            ...detail.turns,
            {
              ...traceDetail().turns[0],
              index: detail.turns.length,
              step_ids: [step.span_id],
            },
          ],
        },
      })
    })
    await nav(page).getByRole("link", { name: "Traces" }).click()
    const row = tableRows(page, "Sessions").filter({
      hasText: PARITY_SESSION.agent,
    })
    await expect(row).toHaveCount(1)
    await row.getByRole("rowheader").click()
    const panel = page.getByRole("complementary", {
      name: `Trace ${PARITY_SESSION.agent}`,
    })
    await expect(
      panel.getByRole("button", {
        name: /^Model request, native-search-attempt,/,
      }),
    ).toBeVisible()
    const search = panel.getByRole("button", {
      name: "Tool, web_search, provider-run, Timing unavailable",
    })
    await search.click()
    await expect(
      panel.getByText("The model invoked web_search, run by its provider."),
    ).toBeVisible()
    await expect(
      panel.getByText(/^Private to the person whose session this is/),
    ).toBeVisible()
    await panel.getByRole("button", { name: "Attributes" }).click()
    await expect(
      panel.getByText("synthetic-native", { exact: true }),
    ).toBeVisible()
    await expect(panel.getByText("Start", { exact: true })).toHaveCount(0)
    await panel.getByText("Timeline", { exact: true }).click()
    const timelineSearch = panel.getByRole("button", {
      name: "Tool, web_search, provider-run, Timing unavailable",
    })
    await timelineSearch.click()
    await expect(timelineSearch).toHaveAttribute("aria-current", "true")
    await expect(timelineSearch.getByText("0 ms", { exact: true })).toHaveCount(
      0,
    )
  })
})

// Against the real gateway, so the surface gate, the list and the session read
// are the server's answers rather than fetch mocks.
test.describe("sessions", () => {
  test("Sessions opens from the rail and a seeded session opens into its spans", async ({
    page,
  }) => {
    await login(page)
    await nav(page).getByRole("link", { name: "Traces" }).click()
    await expect(pageHeading(page, "Traces")).toBeVisible()
    await expect(page).toHaveURL(/\/traces/)

    const row = tableRows(page, "Sessions").filter({
      hasText: PARITY_SESSION.agent,
    })
    await expect(row).toHaveCount(1)
    await row.getByRole("rowheader").click()

    const panel = page.getByRole("complementary", {
      name: `Trace ${PARITY_SESSION.agent}`,
    })
    await expect(
      panel.getByRole("button", {
        name: new RegExp(`^Tool, ${PARITY_SESSION.tool},`),
      }),
    ).toBeVisible()
  })
})
