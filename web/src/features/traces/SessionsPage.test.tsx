import { useLocation } from "@tanstack/react-router"
import { act, screen, waitFor, within } from "@testing-library/react"
import userEvent, { type UserEvent } from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { ScopedBudget } from "@/client"
import { SessionsPage } from "@/features/traces/SessionsPage"
import { jsonResponse, mockApi, renderPage } from "@/tests/activity"
import { organizationMember, scopedBudget } from "@/tests/fixtures"
import {
  gateSummary,
  traceDetail,
  traceSpan,
  traceSummary,
} from "@/tests/traceFixtures"

// The span a gate's check was recorded as, under the tool call it checked.
function gateCheck(gateId: string) {
  return traceSpan({
    span_id: "gate-1",
    parent_span_id: "call-toolu_1",
    kind: "guardrail",
    origin: "otlp",
    outcome: "blocked",
    attributes: {
      "otari.guardrail.profile": gateId,
      "otari.gate.id": gateId,
      "otari.gate.outcome": "fail",
      "otari.gate.blocked": true,
    },
  })
}

afterEach(() => {
  vi.restoreAllMocks()
  window.localStorage.clear()
})

// Answers one route with a 500 and leaves every other read to `mockApi`. The
// refusals sent are returned, so a test can tell when one has been read.
function refuse(
  mock: ReturnType<typeof mockApi>["mock"],
  route: RegExp,
  detail: string,
) {
  const answer = mock.getMockImplementation() as typeof fetch
  const refusals: Response[] = []
  mock.mockImplementation(async (input, init) => {
    if (!route.test(String(input))) return answer(input, init)
    const refusal = jsonResponse({ detail }, 500)
    refusals.push(refusal)
    return refusal
  })
  return refusals
}

// The query string of every read of the session list, in the order sent.
const listReads = (calls: ReturnType<typeof mockApi>["calls"]) =>
  calls
    .filter((call) => /\/traces\?/.test(call.url))
    .map((call) => new URL(call.url, "http://localhost").searchParams)

// The key's own ceiling over every provider, the one the panel reports.
const keyCeiling = (overrides: Partial<ScopedBudget> = {}) =>
  scopedBudget({
    scope_type: "api_token",
    scope_id: "key-1",
    provider_key_id: null,
    max_budget: 10,
    current_spend: 0,
    ...overrides,
  })

function SpanProbe() {
  const { searchStr } = useLocation()
  return (
    <output aria-label="Span in the URL">
      {new URLSearchParams(searchStr).get("span") ?? ""}
    </output>
  )
}

function RangeProbe() {
  const { searchStr } = useLocation()
  return (
    <output aria-label="Range in the URL">
      {new URLSearchParams(searchStr).get("range") ?? ""}
    </output>
  )
}

async function openFirstSession(user: Pick<UserEvent, "click"> = userEvent) {
  const sessions = await screen.findByRole("grid", { name: "Sessions" })
  await user.click(
    await within(sessions).findByRole("row", { name: /claude-code/ }),
  )
  return screen.findByRole("complementary", { name: "Trace claude-code" })
}

// The total At a glance heads its Cost band with.
async function costTotal(peek: HTMLElement) {
  const heading = await within(peek).findByRole("heading", { name: /^Cost / })
  return heading.lastElementChild?.textContent
}

describe("SessionsPage", () => {
  it("opens on the span a link names, and the URL follows the span picked", async () => {
    const user = userEvent.setup()
    const summary = traceSummary()
    const detail = traceDetail()
    mockApi({
      // Off the list, as a link from Activity to an older session is.
      traces: [],
      traceDetail: {
        ...detail,
        spans: detail.spans.map((span) =>
          span.span_id === "llm-2"
            ? { ...span, model: "claude-sonnet-5" }
            : span,
        ),
      },
    })

    renderPage(
      <>
        <SessionsPage />
        <SpanProbe />
      </>,
      `/traces?peek=${summary.trace_id}&peek_workspace=${summary.workspace_id}&span=llm-2`,
    )
    const peek = await screen.findByRole("complementary", {
      name: "Trace claude-code",
    })

    expect(
      await within(peek).findByRole("heading", { name: "claude-sonnet-5" }),
    ).toBeInTheDocument()
    expect(
      within(peek).getByRole("button", { current: true }),
    ).toHaveAccessibleName(/claude-sonnet-5/)

    await user.click(within(peek).getByRole("button", { name: /Bash/ }))

    expect(
      screen.getByRole("status", { name: "Span in the URL" }),
    ).toHaveTextContent("call-toolu_1")
    await user.click(within(peek).getByRole("button", { name: "Close" }))
    await waitFor(() =>
      expect(
        screen.getByRole("status", { name: "Span in the URL" }),
      ).toHaveTextContent(/^$/),
    )
  })

  it("draws no notice band on a session with nothing to say about its content", async () => {
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    await within(peek).findByRole("button", { name: /^Tool, Bash/ })

    // The band carries the notice and draws a rule under it, so it belongs to
    // whatever has something to say. Wrapped by the peek instead, it is drawn
    // for every session whether the notice renders anything or not.
    expect(
      within(peek).queryByRole("region", {
        name: "About this session's content",
      }),
    ).toBeNull()
  })

  it("keeps the session's privacy notice out of the pane a phone hides", async () => {
    const privateDetail = traceDetail({
      spans: traceDetail().spans.map((span) =>
        span.span_id === "call-toolu_1"
          ? { ...span, content: {}, content_private: true }
          : span,
      ),
    })
    mockApi({ traces: [traceSummary()], traceDetail: privateDetail })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    const control = await within(peek).findByRole("button", {
      name: "Open by break-glass",
    })

    // Opened from the list no span is picked, so below md the detail pane is
    // hidden. The notice is the session's, not the picked span's, so neither it
    // nor the controls in it may sit inside that pane.
    expect(control.closest(".hidden")).toBeNull()
    // Capped and scrolled, so a long share list cannot take the panes' height.
    expect(
      within(peek).getByRole("region", {
        name: "About this session's content",
      }),
    ).toHaveClass("overflow-y-auto")
  })

  it("forgets a break-glass opening once the peek closes, so seeing it again is a new recorded opening", async () => {
    const user = userEvent.setup()
    const privateDetail = traceDetail({
      spans: traceDetail().spans.map((span) =>
        span.span_id === "call-toolu_1"
          ? { ...span, content: {}, content_private: true }
          : span,
      ),
    })
    const openedDetail = traceDetail({
      content_access: "break_glass",
      spans: traceDetail().spans.map((span) =>
        span.span_id === "call-toolu_1"
          ? { ...span, content: { command: "pytest -x" } }
          : span,
      ),
    })
    const { mock } = mockApi({
      traces: [traceSummary()],
      traceDetail: privateDetail,
    })
    const answer = mock.getMockImplementation() as typeof fetch
    let openings = 0
    mock.mockImplementation(async (input, init) => {
      if (!/\/break-glass/.test(String(input)) || init?.method !== "POST") {
        return answer(input, init)
      }
      openings += 1
      return jsonResponse(openedDetail)
    })
    renderPage(<SessionsPage />, "/traces")

    const peek = await openFirstSession(user)
    await user.click(
      await screen.findByRole("button", { name: "Open by break-glass" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.type(
      within(dialog).getByRole("textbox", { name: /Reason/ }),
      "HR investigation 2026-17, approved by legal",
    )
    await user.click(
      within(dialog).getByRole("button", { name: "Open and record" }),
    )
    expect(await screen.findByText(/Opened by break-glass/)).toBeInTheDocument()

    await user.click(within(peek).getByRole("button", { name: "Close" }))
    await waitFor(() =>
      expect(
        screen.queryByRole("complementary", { name: "Trace claude-code" }),
      ).toBeNull(),
    )
    await openFirstSession(user)

    expect(
      await screen.findByRole("button", { name: "Open by break-glass" }),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Opened by break-glass/)).toBeNull()
    expect(openings).toBe(1)
  })

  it("lists sessions from the trace API and opens one into its spans", async () => {
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(
      await within(peek).findByRole("button", { name: /^Tool, Bash/ }),
    ).toBeInTheDocument()
    expect(within(peek).getAllByText("gpt-5").length).toBeGreaterThan(0)
  })

  it("counts a session's fallbacks and pins, and what they cost over the first choice", async () => {
    mockApi({
      traces: [
        traceSummary({
          errors: [
            {
              kind: "llm",
              error_class: "status_429",
              error_code: null,
              error_reason: null,
              count: 1,
              recovered: true,
            },
          ],
          fallback_count: 1,
          pinned_count: 3,
          routing_extra_cost: 0.039,
          unpriced_count: 1,
        }),
      ],
    })

    renderPage(<SessionsPage />, "/traces")
    const sessions = await screen.findByRole("grid", { name: "Sessions" })
    const row = await within(sessions).findByRole("row", {
      name: /claude-code/,
    })

    expect(within(row).getByText("Rate limited")).toBeInTheDocument()
    expect(within(row).getByText("1 fallback")).toBeInTheDocument()
    expect(within(row).getByText("3 pinned")).toBeInTheDocument()
    expect(within(row).getByText("1 unpriced")).toBeInTheDocument()
    expect(within(row).getByText("+$0.039")).toBeInTheDocument()
    expect(
      within(row).getByText("0.039 dollars over the first choice's rates"),
    ).toBeInTheDocument()
  })

  it("marks nothing on a session that never left its first choice", async () => {
    mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces")
    const sessions = await screen.findByRole("grid", { name: "Sessions" })
    const row = await within(sessions).findByRole("row", {
      name: /claude-code/,
    })

    expect(within(row).queryByText(/fallback|pinned/)).not.toBeInTheDocument()
    expect(within(row).queryByText(/^\+\$/)).not.toBeInTheDocument()
  })

  it("lists the models each session used beside its name", async () => {
    mockApi({
      traces: [
        traceSummary({
          models: [
            { model: "kimi-k2.6", name: "Kimi K2.6", maker: "moonshotai" },
            {
              model: "deepseek/deepseek-v4.1-flash",
              name: "DeepSeek V4.1 Flash",
              maker: "deepseek",
            },
          ],
        }),
      ],
    })

    renderPage(<SessionsPage />, "/traces")
    const sessions = await screen.findByRole("grid", { name: "Sessions" })

    const headers = within(sessions)
      .getAllByRole("columnheader")
      .map((header) => header.textContent)
    expect(headers.slice(0, 4)).toEqual([
      "Last activity",
      "Name",
      "Total cost",
      "Errors",
    ])
    const row = await within(sessions).findByRole("row", {
      name: /claude-code/,
    })
    expect(
      within(row).getByRole("gridcell", {
        name: "Kimi K2.6, and 1 other model: DeepSeek V4.1 Flash",
      }),
    ).toBeInTheDocument()
  })

  it("names who ran a session on hover in the table, and beside the avatar on a phone", async () => {
    const theo = organizationMember({
      user_id: "theo",
      attribution_user_id: "theo",
      email: "theo.okafor@example.com",
      full_name: "Theo Okafor",
    })
    mockApi({
      members: [theo],
      callerId: "someone-else",
      traces: [
        traceSummary({ trace_id: "t-theo", user_id: "theo" }),
        traceSummary({ trace_id: "t-svc", user_id: "svc-nightly-export" }),
      ],
    })

    const { unmount } = renderPage(<SessionsPage />, "/traces")
    const sessions = await screen.findByRole("grid", { name: "Sessions" })
    await within(sessions).findByText("Theo Okafor")
    // The table shows the avatar alone; the name is read out, not drawn.
    expect(within(sessions).getByText("Theo Okafor")).toHaveClass("sr-only")
    expect(screen.queryByText("theo.okafor@example.com")).toBeNull()
    unmount()

    const realMatchMedia = window.matchMedia
    window.matchMedia = ((query: string) => ({
      matches: true,
      media: query,
      onchange: null,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
      addListener: () => undefined,
      removeListener: () => undefined,
      dispatchEvent: () => false,
    })) as typeof window.matchMedia
    try {
      renderPage(<SessionsPage />, "/traces")
      const name = await screen.findByText("Theo Okafor")
      expect(name).not.toHaveClass("sr-only")
      expect(screen.getByText("svc-nightly-export")).not.toHaveClass("truncate")
    } finally {
      window.matchMedia = realMatchMedia
    }
  })

  it("says why a span has no input, and links how to keep it where it could be kept", async () => {
    const user = userEvent.setup()
    const summary = traceSummary()
    const detail = traceDetail()
    mockApi({
      traces: [],
      // Exported by Claude Code, so its command could have been kept.
      traceDetail: {
        ...detail,
        spans: detail.spans.map((span) =>
          span.span_id === "call-toolu_1"
            ? { ...span, origin: "otlp" as const, operation: "tool" }
            : span,
        ),
      },
    })

    renderPage(
      <SessionsPage />,
      `/traces?peek=${summary.trace_id}&peek_workspace=${summary.workspace_id}&span=llm-1`,
    )
    const peek = await screen.findByRole("complementary", {
      name: "Trace claude-code",
    })

    expect(
      await within(peek).findByText(
        "Otari never keeps what a model request sent or got back.",
      ),
    ).toBeInTheDocument()
    expect(
      within(peek).queryByRole("link", { name: /How to keep it/ }),
    ).not.toBeInTheDocument()

    await user.click(within(peek).getByRole("button", { name: /^Tool, Bash/ }))

    expect(
      await within(peek).findByText("Its command is not shown."),
    ).toBeInTheDocument()
    expect(
      within(peek).getByRole("link", { name: /How to keep it/ }),
    ).toHaveAttribute(
      "href",
      "https://github.com/mozilla-ai/otari/blob/main/docs/sessions.md#keep-what-a-session-was-about",
    )

    await user.click(within(peek).getByRole("button", { name: "Log view" }))
    await user.click(
      within(peek).getByRole("button", { name: /Request \(req-1\)/ }),
    )

    expect(
      within(peek).getByText("Its prompt is not shown."),
    ).toBeInTheDocument()
    expect(within(peek).queryByText("No input or output")).toBeNull()
  })

  it("says why an explained span has no input, beside why it was blocked", async () => {
    const user = userEvent.setup()
    const summary = traceSummary()
    const detail = traceDetail()
    mockApi({
      traces: [],
      traceDetail: {
        ...detail,
        spans: detail.spans.map((span) =>
          span.span_id === "call-toolu_1"
            ? {
                ...span,
                origin: "otlp" as const,
                operation: "tool",
                outcome: "blocked" as const,
              }
            : span,
        ),
      },
    })

    renderPage(
      <SessionsPage />,
      `/traces?peek=${summary.trace_id}&peek_workspace=${summary.workspace_id}&span=llm-1`,
    )
    const peek = await screen.findByRole("complementary", {
      name: "Trace claude-code",
    })

    expect(
      await within(peek).findByText(
        "Otari never keeps what a model request sent or got back.",
      ),
    ).toBeInTheDocument()

    await user.click(within(peek).getByRole("button", { name: /^Tool, Bash/ }))

    expect(
      await within(peek).findByText("Blocked before it ran."),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText("Its command is not shown."),
    ).toBeInTheDocument()
    expect(
      within(peek).getByRole("link", { name: /How to keep it/ }),
    ).toBeInTheDocument()
  })

  it("says why a tool shows no input beside the output it kept", async () => {
    const user = userEvent.setup()
    const summary = traceSummary()
    const detail = traceDetail()
    mockApi({
      traces: [],
      // A routed call whose output was kept and whose arguments were not.
      traceDetail: {
        ...detail,
        spans: detail.spans.map((span) =>
          span.span_id === "call-toolu_1"
            ? { ...span, content: { "tool.output": "3 files changed" } }
            : span,
        ),
      },
    })

    renderPage(
      <SessionsPage />,
      `/traces?peek=${summary.trace_id}&peek_workspace=${summary.workspace_id}&span=call-toolu_1`,
    )
    const peek = await screen.findByRole("complementary", {
      name: "Trace claude-code",
    })

    expect(
      await within(peek).findByText("Its arguments are not shown."),
    ).toBeInTheDocument()
    expect(within(peek).getByText("Output")).toBeInTheDocument()
    expect(within(peek).getAllByText(/3 files changed/).length).toBeGreaterThan(
      0,
    )

    await user.click(within(peek).getByRole("button", { name: "Log view" }))
    await user.click(within(peek).getByRole("button", { name: /\(call-too\)/ }))

    expect(
      within(peek).getByText("Its arguments are not shown."),
    ).toBeInTheDocument()
  })

  it("says what a gate checked is not shown, and links how to keep it", async () => {
    const summary = traceSummary()
    const detail = traceDetail()
    mockApi({
      traces: [],
      traceDetail: {
        ...detail,
        spans: [...detail.spans, gateCheck("no-changelog")],
      },
    })

    renderPage(
      <SessionsPage />,
      `/traces?peek=${summary.trace_id}&peek_workspace=${summary.workspace_id}&span=gate-1`,
    )
    const peek = await screen.findByRole("complementary", {
      name: "Trace claude-code",
    })

    expect(
      await within(peek).findByText(/What the gate checked is not shown\./),
    ).toBeInTheDocument()
    expect(
      within(peek).getByRole("link", { name: /How to keep it/ }),
    ).toHaveAttribute(
      "href",
      "https://github.com/mozilla-ai/otari/blob/main/docs/sessions.md#keep-what-a-session-was-about",
    )
  })

  it("reads an opened session in the workspace its list entry names", async () => {
    const { calls } = mockApi({
      traces: [traceSummary()],
      traceDetail: traceDetail(),
    })

    renderPage(<SessionsPage />, "/traces")
    await openFirstSession()

    await vi.waitFor(() =>
      expect(
        calls.some((call) =>
          call.url.includes(
            `/traces/${traceSummary().trace_id}?workspace_id=${traceSummary().workspace_id}`,
          ),
        ),
      ).toBe(true),
    )
  })

  it("leads an opened session with its spend against the key's ceiling", async () => {
    const summary = traceSummary({ api_key_id: "key-1", cost: 0.5 })
    mockApi({
      traces: [summary],
      traceDetail: traceDetail({ summary }),
      ceilings: [keyCeiling({ max_budget: 10, current_spend: 6 })],
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(
      await within(peek).findByText(
        /This session is 5\.0% of this key's \$10\.00 ceiling, which has \$6\.00 spent this period\./,
      ),
    ).toBeInTheDocument()
    expect(
      within(peek).getByRole("progressbar", {
        name: "This key's spend against its ceiling",
      }),
    ).toBeInTheDocument()
  })

  it("says when a key has no ceiling of its own", async () => {
    const summary = traceSummary({ api_key_id: "key-2" })
    mockApi({
      traces: [summary],
      traceDetail: traceDetail({ summary }),
      ceilings: [keyCeiling()],
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(
      await within(peek).findByText(/This key has no spend ceiling of its own/),
    ).toBeInTheDocument()
  })

  it("does not ask a tenant for the deployment's ceilings", async () => {
    const summary = traceSummary({ api_key_id: "key-1" })
    const { calls } = mockApi({
      traces: [summary],
      traceDetail: traceDetail({ summary }),
      deploymentOperator: false,
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(await costTotal(peek)).toBe("$0.020")
    expect(calls.some((call) => call.url.includes("/scoped-budgets"))).toBe(
      false,
    )
  })

  it("shows how much of the session's and a call's prompt came from the cache", async () => {
    const detail = traceDetail()
    const spans = detail.spans.map((span) =>
      span.span_id === "llm-1"
        ? {
            ...span,
            input_tokens: 48_210,
            cache_read_tokens: 41_900,
            cache_write_tokens: 6_010,
            reasoning_tokens: 12,
          }
        : span,
    )
    mockApi({ traces: [traceSummary()], traceDetail: { ...detail, spans } })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    await userEvent.hover(
      await within(peek).findByRole("button", { name: "48,212 tokens" }),
    )
    expect(await screen.findByText("Cached")).toBeInTheDocument()
    expect(screen.getByText("86.9%")).toBeInTheDocument()
    await userEvent.click(
      within(peek).getAllByRole("button", { name: /^Model request, gpt-5/ })[0],
    )
    await userEvent.click(
      await within(peek).findByRole("button", { name: "Attributes" }),
    )
    expect(within(peek).getByText("48,210 (41,900 cached)")).toBeInTheDocument()
    expect(within(peek).getByText("Cache write tokens")).toBeInTheDocument()
    expect(within(peek).getByText("Reasoning tokens")).toBeInTheDocument()
  })

  it("maps at a glance what fills the session's context window", async () => {
    const detail = traceDetail()
    const spans = detail.spans.map((span) =>
      span.span_id === "llm-1"
        ? {
            ...span,
            model: "claude-sonnet-4-5",
            input_tokens: 39_600,
            context_window: 200_000,
            attributes: {
              "otari.context.system_chars": 4_000,
              "otari.context.tools_chars": 12_000,
              "otari.context.user_chars": 3_000,
              "otari.context.assistant_chars": 5_000,
              "otari.context.tool_result_chars": 30_000,
              "otari.context.file_chars": 4_000,
              "otari.context.tool_count": 12,
              "otari.context.message_count": 41,
            },
          }
        : span,
    )
    mockApi({ traces: [traceSummary()], traceDetail: { ...detail, spans } })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    const context = await within(peek).findByRole("region", {
      name: "Context",
    })

    expect(within(context).getByText("39.6k / 200k")).toBeInTheDocument()
    expect(within(context).getByText("20% full")).toBeInTheDocument()
    expect(
      within(context).queryByText(/claude-sonnet-4-5/),
    ).not.toBeInTheDocument()
    expect(
      within(context).getByRole("button", {
        name: /^Tool definitions: .*12 tool definitions/,
      }),
    ).toBeInTheDocument()
    expect(
      within(context).getByRole("button", { name: /^Free:/ }),
    ).toBeInTheDocument()
    expect(
      within(context).getByText(
        "From the session's only request. The split is estimated from its size; the total is exact.",
      ),
    ).toBeInTheDocument()
  })

  it("falls back to the cache split at a glance, and gives a model request no Context tab", async () => {
    const detail = traceDetail()
    const spans = detail.spans.map((span) =>
      span.span_id === "llm-1"
        ? {
            ...span,
            input_tokens: 1_000,
            cache_read_tokens: 600,
            context_window: null,
          }
        : span,
    )
    mockApi({ traces: [traceSummary()], traceDetail: { ...detail, spans } })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    const context = await within(peek).findByRole("region", {
      name: "Context",
    })

    expect(within(context).getByText("1.0k")).toBeInTheDocument()
    // Said once, under the map, rather than also beside the total.
    expect(
      within(context).queryByText("Window unknown"),
    ).not.toBeInTheDocument()
    expect(
      within(context).getByText(
        /window is unknown, so free space is not shown/,
      ),
    ).toBeInTheDocument()
    expect(
      within(context).getByRole("button", { name: /^Cache read:/ }),
    ).toBeInTheDocument()
    expect(
      within(context).getByText(
        /The split is the provider's own\..*window is unknown/,
      ),
    ).toBeInTheDocument()
    await userEvent.click(
      within(peek).getAllByRole("button", { name: /^Model request, gpt-5/ })[0],
    )
    expect(
      await within(peek).findByRole("button", { name: "Attributes" }),
    ).toBeInTheDocument()
    expect(
      within(peek).queryByRole("button", { name: "Context" }),
    ).not.toBeInTheDocument()
  })

  it("opens the span a gateway decision is about", async () => {
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    await userEvent.click(
      await within(peek).findByRole("button", {
        name: /^Fallback\s?[\d:]*\s?gpt-5 failed\s?Failed with error\. Routing tried the next candidate\./,
      }),
    )

    expect(
      await within(peek).findByRole("button", { name: "Attributes" }),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText("error, routing tried the next candidate"),
    ).toBeInTheDocument()
  })

  it("lists the gates the agent's hook ran, and opens the check that blocked", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        spans: [...detail.spans, gateCheck("no-changelog")],
        gates: [
          gateSummary({
            gate_id: "no-changelog",
            message: "CHANGELOG.md is generated.",
            passed: 12,
            blocked: 1,
            flagged: 0,
            undecided: 0,
            span_id: "gate-1",
          }),
          gateSummary({
            gate_id: "python-needs-check",
            passed: 2,
            blocked: 0,
            flagged: 0,
            undecided: 0,
            span_id: null,
          }),
          gateSummary({ gate_id: "no-secret-reads", span_id: null }),
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    const gatesTab = await within(peek).findByRole("button", {
      name: "Gates · 1 blocked",
    })
    await userEvent.click(gatesTab)

    expect(
      await within(peek).findByText(
        "2 gates ran 15 checks, and stopped the agent once.",
      ),
    ).toBeInTheDocument()
    const gate = within(peek).getByRole("button", { name: /^no-changelog/ })
    expect(gate).toHaveTextContent("1 blocked")
    expect(gate).toHaveTextContent("12 passed")
    expect(gate).toHaveTextContent("CHANGELOG.md is generated.")
    const unlinked = within(peek).getByRole("button", {
      name: /^python-needs-check/,
    })
    expect(unlinked).toHaveTextContent("2 passed")
    expect(unlinked).toBeDisabled()
    expect(
      within(peek).getByText("Did not run in this session"),
    ).toBeInTheDocument()
    expect(within(peek).getByText("no-secret-reads")).toBeInTheDocument()

    await userEvent.click(gate)

    await waitFor(() =>
      expect(
        within(peek).getByRole("button", { current: true }),
      ).toHaveAccessibleName(/no-changelog/),
    )
    expect(
      within(peek).getByRole("button", { name: "Attributes" }),
    ).toBeInTheDocument()
  })

  it("brings the check a gate blocked into view, inside a collapsed turn", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        spans: [...detail.spans, gateCheck("no-changelog")],
        gates: [
          gateSummary({
            gate_id: "no-changelog",
            passed: 0,
            blocked: 1,
            flagged: 0,
            undecided: 0,
            span_id: "gate-1",
          }),
        ],
      },
    })
    const scrolled = vi.spyOn(Element.prototype, "scrollIntoView")

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    await userEvent.click(
      await within(peek).findByRole("button", { name: "Collapse all" }),
    )
    expect(
      within(peek).queryByRole("button", { name: /^Tool, Bash/ }),
    ).not.toBeInTheDocument()
    await userEvent.click(within(peek).getByRole("button", { name: /^Gates/ }))
    await userEvent.click(
      await within(peek).findByRole("button", { name: /^no-changelog/ }),
    )

    await waitFor(() =>
      expect(
        within(peek).getByRole("button", { current: true }),
      ).toHaveAccessibleName(/no-changelog/),
    )
    const check = within(peek).getByRole("button", { current: true })
    expect(scrolled.mock.contexts).toContain(check)
    expect(
      within(peek).getByRole("button", { name: /^Tool, Bash/ }),
    ).toBeInTheDocument()
    scrolled.mockRestore()
  })

  it("marks a tool call's error result in the tree without calling it an error", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        spans: detail.spans.map((span) =>
          span.span_id === "call-toolu_1"
            ? { ...span, attributes: { "otari.tool.succeeded": false } }
            : span,
        ),
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    const bash = await within(peek).findByRole("button", {
      name: /^Tool, Bash/,
    })

    expect(within(bash).getByText("Error result")).toBeInTheDocument()
    expect(within(bash).queryByText("Error")).not.toBeInTheDocument()
  })

  it("estimates what a tool call cost, and says what went into it", async () => {
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...traceDetail(),
        tool_costs: [
          {
            span_id: "call-toolu_1",
            total: 0.62,
            calling: 0.01,
            writing: 0.05,
            rereading: 0.56,
            result_tokens: 12_300,
            later_requests: 41,
            calls_sharing_request: 2,
            calls_sharing_result: 1,
            subagent: null,
          },
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    await userEvent.click(
      await within(peek).findByRole("button", { name: /^Tool, Bash/ }),
    )

    // On the call's row in the tree and on its card.
    expect(await within(peek).findAllByText("≈ $0.62")).toHaveLength(2)
    expect(
      within(peek).getByRole("button", { name: "Re-reading it" }),
    ).toBeInTheDocument()
    expect(within(peek).getByText("in 41 later requests")).toBeInTheDocument()
    expect(within(peek).getByText("≈ 12,300 tokens")).toBeInTheDocument()
    expect(
      within(peek).getByText("shared with 1 other call"),
    ).toBeInTheDocument()
  })

  it("says at a glance what a session did and where its time went", async () => {
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(await within(peek).findByText("At a glance")).toBeInTheDocument()
    expect(
      within(peek).getByRole("button", { name: /^\d+ tool calls?$/ }),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText(/^\d+ turns? · \d+ tool calls?/),
    ).toBeInTheDocument()
    expect(within(peek).getByText("Running tools")).toBeInTheDocument()
  })

  it("says in the header how many gates the hooks ran", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        spans: [
          ...detail.spans,
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "call-toolu_1",
            kind: "guardrail",
            attributes: {
              "otari.gate.id": "no-secrets",
              "otari.gate.outcome": "pass",
            },
          }),
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(
      await within(peek).findByRole("button", { name: "1 gate run" }),
    ).toBeInTheDocument()
  })

  it("says what a judge gate's model requests used and cost", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        gates: [
          gateSummary({
            gate_id: "writing-style",
            passed: 1,
            span_id: "judge-1",
          }),
        ],
        spans: [
          ...detail.spans,
          traceSpan({
            span_id: "judge-1",
            parent_span_id: "call-toolu_1",
            kind: "guardrail",
            model: "claude-haiku-4-5-20251001",
            input_tokens: 6693,
            output_tokens: 111,
            cache_write_tokens: 6684,
            cost: 0.0139,
            attributes: {
              "otari.gate.id": "writing-style",
              "otari.gate.outcome": "pass",
            },
          }),
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(
      await within(peek).findByText(
        /^Judge gates made 1 model request, for \$0\.01\d*\.$/,
      ),
    ).toBeInTheDocument()
    await userEvent.click(
      await within(peek).findByRole("button", { name: /^Gates/ }),
    )
    await userEvent.click(
      await within(peek).findByRole("button", { name: /^writing-style/ }),
    )
    expect(
      await within(peek).findByText("Its model requests"),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText(
        "6,693 input (6,684 written to the cache), 111 output",
      ),
    ).toBeInTheDocument()
  })

  it("says what each tool cost across the session, opening its dearest call", async () => {
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...traceDetail(),
        tool_costs: [
          {
            span_id: "call-toolu_1",
            total: 0.62,
            calling: 0.01,
            writing: 0.05,
            rereading: 0.56,
            result_tokens: 12_300,
            later_requests: 41,
            calls_sharing_request: 1,
            calls_sharing_result: 1,
            subagent: null,
          },
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    expect(await within(peek).findByText("Cost by tool")).toBeInTheDocument()
    await userEvent.click(
      within(peek).getByRole("button", {
        name: /^Bash, 1 call, about \$0\.62/,
      }),
    )

    expect(
      await within(peek).findByRole("button", { name: /^Tool, Bash/ }),
    ).toHaveAttribute("aria-current", "true")
  })

  it("shows a quiet session's cost", async () => {
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(await costTotal(peek)).toBe("$0.020")
  })

  it("heads an open session with the total At a glance gives it", async () => {
    // The spans on screen sum to $0.0123; the session recorded $1.9711.
    const summary = traceSummary({ cost: 1.9711 })
    mockApi({
      traces: [summary],
      traceDetail: traceDetail({
        summary,
        spans: traceDetail().spans.map((span) =>
          span.span_id === "llm-1" ? { ...span, cost: 0.0123 } : span,
        ),
      }),
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(await costTotal(peek)).toBe("$1.97")
    const heading = within(peek).getByRole("heading", { name: "claude-code" })
    const header = heading.parentElement?.parentElement as HTMLElement
    expect(within(header).getByText("$1.97")).toBeInTheDocument()
    // The session's own row in the tree says the same, where a span's row
    // keeps the four places of its own cost.
    const tree = within(peek).getByRole("list", { name: "Spans" })
    const [session] = within(tree).getAllByRole("button")
    expect(within(session).getByText("$1.97")).toBeInTheDocument()
    expect(within(tree).getByText("$0.012")).toBeInTheDocument()
  })

  it("reads an open session's totals from its own read, not the list's snapshot", async () => {
    mockApi({
      traces: [traceSummary({ cost: 0.5 })],
      traceDetail: traceDetail({ summary: traceSummary({ cost: 2 }) }),
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(await costTotal(peek)).toBe("$2.00")
  })

  it("says what a gate is and what its check read when it is opened", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        spans: [
          ...detail.spans,
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "call-toolu_1",
            kind: "guardrail",
            origin: "otlp",
            name: "gate:no-changelog",
            operation: "pre_tool_use.edit_target",
            outcome: "blocked",
            attributes: {
              "otari.gate.id": "no-changelog",
              "otari.gate.outcome": "fail",
              "otari.gate.blocked": true,
              "otari.policy.digest": "0123456789abcdef",
            },
            content: { "gate.evidence": "CHANGELOG.md" },
          }),
        ],
        gates: [
          gateSummary({
            gate_id: "no-changelog",
            blocked: 1,
            span_id: "gate-1",
            message: "CHANGELOG.md is generated.",
          }),
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    await userEvent.click(
      await within(peek).findByRole("button", { name: /^Gates/ }),
    )
    await userEvent.click(
      await within(peek).findByRole("button", { name: /^no-changelog/ }),
    )

    expect(
      await within(peek).findByText("The gate stopped the agent here."),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText("CHANGELOG.md is generated."),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText("Before the agent edits a file"),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText("Required: stops the agent when it fails"),
    ).toBeInTheDocument()
    expect(within(peek).getByText("What it checked")).toBeInTheDocument()
  })

  it("starts a tool call closed, its gates one row inside it", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        spans: [
          ...detail.spans,
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "call-toolu_1",
            kind: "guardrail",
            origin: "otlp",
            outcome: "blocked",
            attributes: {
              "otari.gate.id": "no-changelog",
              "otari.gate.outcome": "fail",
              "otari.gate.blocked": true,
            },
          }),
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    const tool = await within(peek).findByRole("button", {
      name: /^Tool, Bash/,
    })

    expect(
      within(peek).queryByRole("button", { name: /Gates · 1 blocked/ }),
    ).not.toBeInTheDocument()
    await userEvent.click(
      within(tool.closest("li") as HTMLElement).getByRole("button", {
        name: "Expand",
      }),
    )
    expect(
      await within(peek).findByRole("button", { name: /Gates · 1 blocked/ }),
    ).toBeInTheDocument()
    expect(
      within(peek).queryByRole("button", { name: /no-changelog/ }),
    ).not.toBeInTheDocument()
  })

  it("charts the sessions active each minute of the last hour", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?range=1h")

    expect(
      await screen.findByText("Active sessions / minute"),
    ).toBeInTheDocument()
    await waitFor(() =>
      expect(
        calls.some(
          (call) =>
            call.url.includes("/traces/series") &&
            call.url.includes("bucket=1m"),
        ),
      ).toBe(true),
    )
  })

  it("counts a gate that could not decide but held the agent as stopping it", async () => {
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...traceDetail(),
        gates: [gateSummary({ gate_id: "judge-review", refused: 1 })],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()
    await userEvent.click(
      await within(peek).findByRole("button", { name: "Gates · 1 blocked" }),
    )

    expect(
      await within(peek).findByText(
        "1 gate ran 1 check, and stopped the agent once.",
      ),
    ).toBeInTheDocument()
    expect(
      within(peek).getByText("1 could not decide, blocked"),
    ).toBeInTheDocument()
  })

  it("opens a link to a gate check with the tool call above it opened", async () => {
    const summary = traceSummary()
    const detail = traceDetail()
    mockApi({
      traces: [],
      traceDetail: {
        ...detail,
        spans: [
          ...detail.spans,
          traceSpan({
            span_id: "gate-1",
            parent_span_id: "call-toolu_1",
            kind: "guardrail",
            origin: "otlp",
            outcome: "blocked",
            attributes: {
              "otari.guardrail.profile": "no-changelog",
              "otari.gate.id": "no-changelog",
              "otari.gate.outcome": "fail",
              "otari.gate.blocked": true,
            },
          }),
        ],
      },
    })

    renderPage(
      <SessionsPage />,
      `/traces?peek=${summary.trace_id}&peek_workspace=${summary.workspace_id}&span=gate-1`,
    )
    const peek = await screen.findByRole("complementary", {
      name: "Trace claude-code",
    })

    await waitFor(() =>
      expect(
        within(peek).getByRole("button", { current: true }),
      ).toHaveAccessibleName(/no-changelog/),
    )
  })

  it("leaves open a tool call another agent did work under", async () => {
    const detail = traceDetail()
    mockApi({
      traces: [traceSummary()],
      traceDetail: {
        ...detail,
        spans: [
          ...detail.spans,
          traceSpan({
            span_id: "sub-llm",
            parent_span_id: "call-toolu_1",
            kind: "llm",
            model: "subagent-model",
          }),
        ],
      },
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    const tool = await within(peek).findByRole("button", {
      name: /^Tool, Bash/,
    })
    expect(
      within(tool.closest("li") as HTMLElement).getByRole("button", {
        name: "Collapse",
      }),
    ).toBeInTheDocument()
  })

  it("says a withheld span is private in the Log tab too, not that it has no input", async () => {
    const user = userEvent.setup()
    mockApi({
      traces: [traceSummary()],
      traceDetail: traceDetail({
        spans: traceDetail().spans.map((span) =>
          span.span_id === "call-toolu_1"
            ? { ...span, content: {}, content_private: true }
            : span,
        ),
      }),
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)
    await user.click(
      await within(peek).findByRole("button", { name: "Log view" }),
    )
    await user.click(await within(peek).findByRole("button", { name: /Bash/ }))

    expect(
      await within(peek).findByText(/^Private to the person/),
    ).toBeInTheDocument()
    expect(within(peek).queryByText("No input or output")).toBeNull()
  })

  it("has no Gates tab for a session no hook reported to", async () => {
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(
      await within(peek).findByRole("button", { name: "Log view" }),
    ).toBeInTheDocument()
    expect(
      within(peek).queryByRole("button", { name: /^Gates/ }),
    ).not.toBeInTheDocument()
  })

  it("says so when the session list cannot be read", async () => {
    const { mock } = mockApi()
    refuse(mock, /\/traces\?/, "Trace store unavailable")

    renderPage(<SessionsPage />, "/traces")

    expect(
      await screen.findByText(/Trace store unavailable/),
    ).toBeInTheDocument()
  })

  it("says inside the open panel when the session's spans cannot be read", async () => {
    const { mock } = mockApi({ traces: [traceSummary()] })
    refuse(mock, /\/traces\/s-/, "Trace store unavailable")

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(await within(peek).findByRole("alert")).toHaveTextContent(
      "Trace store unavailable",
    )
    expect(
      within(peek).queryByRole("status", { name: "Loading the spans" }),
    ).not.toBeInTheDocument()
  })

  it("still reports what a session cost when the key's ceiling cannot be read", async () => {
    const summary = traceSummary({ api_key_id: "key-1", cost: 0.5 })
    const { mock } = mockApi({
      traces: [summary],
      traceDetail: traceDetail({ summary }),
    })
    const refusals = refuse(mock, /\/scoped-budgets/, "Budgets unavailable")

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    // A refused read renders as one still in flight does, so wait for the
    // refusal to be read and its result to reach the page before asserting
    // that it added nothing.
    await vi.waitFor(() => expect(refusals[0]?.bodyUsed).toBe(true))
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0))
      await new Promise((resolve) => setTimeout(resolve, 0))
    })

    expect(await costTotal(peek)).toBe("$0.50")
    expect(within(peek).queryByText(/ceiling/)).not.toBeInTheDocument()
    expect(within(peek).queryByRole("progressbar")).not.toBeInTheDocument()
  })

  it("tells a key with only a per-provider ceiling that it has none of its own", async () => {
    const summary = traceSummary({ api_key_id: "key-1" })
    mockApi({
      traces: [summary],
      traceDetail: traceDetail({ summary }),
      ceilings: [keyCeiling({ provider_key_id: "provider-key-1" })],
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession()

    expect(
      await within(peek).findByText(/This key has no spend ceiling of its own/),
    ).toBeInTheDocument()
    expect(within(peek).queryByRole("progressbar")).not.toBeInTheDocument()
  })

  it("searches sessions from the first page", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?page=2")
    await vi.waitFor(() => expect(listReads(calls)[0]?.get("skip")).toBe("100"))
    await user.type(
      await screen.findByRole("searchbox", { name: "Search sessions" }),
      "codex",
    )

    await vi.waitFor(() =>
      expect(
        listReads(calls).some(
          (params) => params.get("q") === "codex" && params.get("skip") === "0",
        ),
      ).toBe(true),
    )
  })

  it("edits the search mid-text without the caret jumping to the end", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces")
    const search = await screen.findByRole("searchbox", {
      name: "Search sessions",
    })
    await user.type(search, "deepseek")
    await user.keyboard("{ArrowLeft>4/}XY")

    expect(search).toHaveValue("deepXYseek")
    await vi.waitFor(() =>
      expect(listReads(calls).at(-1)?.get("q")).toBe("deepXYseek"),
    )
  })

  it("stops the search at the 128 characters the API accepts", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces")
    const search = await screen.findByRole("searchbox", {
      name: "Search sessions",
    })
    await user.click(search)
    await user.paste("x".repeat(150))

    expect(search).toHaveValue("x".repeat(128))
    await vi.waitFor(() =>
      expect(listReads(calls).at(-1)?.get("q")).toBe("x".repeat(128)),
    )
  })

  it("names the search when nothing matches it", async () => {
    mockApi({ traces: [] })

    renderPage(<SessionsPage />, "/traces?q=codex")

    expect(
      await screen.findByText("No sessions in this window match “codex”."),
    ).toBeInTheDocument()
  })

  it("reads the window a link names", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })
    const start = "2026-10-01T00:00:00.000Z"
    const end = "2026-10-02T00:00:00.000Z"

    renderPage(<SessionsPage />, `/traces?start_date=${start}&end_date=${end}`)

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    const [params] = listReads(calls)
    expect(params.get("start")).toBe(start)
    expect(params.get("end")).toBe(end)
  })

  it("reads a window with only a start as running to now", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })
    const start = "2026-10-01T00:00:00.000Z"

    renderPage(<SessionsPage />, `/traces?start_date=${start}`)

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    const [params] = listReads(calls)
    expect(params.get("start")).toBe(start)
    expect(Date.parse(params.get("end") ?? "")).toBeGreaterThan(
      Date.parse(start),
    )
  })

  it("sends the filters the Overview tabs share with the list, count and chart", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(
      <SessionsPage />,
      "/traces?user_id=u1&user_id=u2&api_key_id=k1&status=error",
    )

    await waitFor(() =>
      expect(
        ["/traces?", "/traces/count", "/traces/series"].every((route) =>
          calls.some((call) => call.url.includes(route)),
        ),
      ).toBe(true),
    )
    for (const call of calls.filter((c) => c.url.includes("/traces"))) {
      if (/\/traces\/[^?]+/.test(call.url) && !/count|series/.test(call.url))
        continue
      const params = new URL(call.url, "http://localhost").searchParams
      expect(params.getAll("user_id")).toEqual(["u1", "u2"])
      expect(params.getAll("api_key_id")).toEqual(["k1"])
      expect(params.get("has_error")).toBe("true")
    }
  })

  it("reads status=success as sessions without an error", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?status=success")

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    expect(listReads(calls)[0].get("has_error")).toBe("false")
  })

  it("sends a model filter with the list", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?model=gpt-5.6&model=claude-x")

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    expect(listReads(calls)[0].getAll("model")).toEqual(["gpt-5.6", "claude-x"])
  })

  it("sends no has_error for a status with no session meaning", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?status=absorbed")

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    expect(listReads(calls)[0].has("has_error")).toBe(false)
  })

  it("corrects a range this page has no preset for", async () => {
    mockApi({ traces: [traceSummary()] })

    renderPage(
      <>
        <SessionsPage />
        <RangeProbe />
      </>,
      "/traces?range=90d",
    )

    await waitFor(() =>
      expect(
        screen.getByRole("status", { name: "Range in the URL" }),
      ).not.toHaveTextContent("90d"),
    )
  })

  it("keeps the range alone when explicit bounds are present", async () => {
    mockApi({ traces: [traceSummary()] })

    renderPage(
      <>
        <SessionsPage />
        <RangeProbe />
      </>,
      "/traces?range=90d&start_date=2026-10-01T00:00:00.000Z&end_date=2026-10-02T00:00:00.000Z",
    )

    await screen.findByRole("grid", { name: "Sessions" })
    expect(
      screen.getByRole("status", { name: "Range in the URL" }),
    ).toHaveTextContent("90d")
  })

  it("omits its heading when embedded", async () => {
    mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage embedded />, "/traces")

    await screen.findByRole("grid", { name: "Sessions" })
    expect(screen.queryByRole("heading", { level: 1 })).not.toBeInTheDocument()
  })

  it("asks for the next page of sessions", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({
      traces: Array.from({ length: 26 }, (_, index) =>
        traceSummary({ trace_id: `s-${index}` }),
      ),
    })

    renderPage(<SessionsPage />, "/traces?size=25")
    const next = await screen.findByRole("button", {
      name: "Next page, Sessions",
    })
    // Enabled once the count says there is more than one page.
    await waitFor(() => expect(next).toBeEnabled())
    await user.click(next)

    await vi.waitFor(() =>
      expect(
        listReads(calls).some(
          (params) =>
            params.get("skip") === "25" && params.get("limit") === "25",
        ),
      ).toBe(true),
    )
  })

  it("sorts by a column from the first page, largest first, and flips on a second press", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?page=2")
    await vi.waitFor(() =>
      expect(listReads(calls)[0]?.get("sort")).toBe("last_activity"),
    )
    const cost = await screen.findByRole("columnheader", { name: /Total cost/ })
    await user.click(cost)

    await vi.waitFor(() =>
      expect(listReads(calls).at(-1)?.toString()).toMatch(
        /skip=0.*sort=cost&order=desc/,
      ),
    )
    expect(cost).toHaveAttribute("aria-sort", "descending")

    await user.click(cost)

    await vi.waitFor(() =>
      expect(listReads(calls).at(-1)?.get("order")).toBe("asc"),
    )
    expect(cost).toHaveAttribute("aria-sort", "ascending")
  })

  it("reads the sort a link names", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?sort=errors&order=asc")

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    expect(listReads(calls)[0].toString()).toMatch(/sort=errors&order=asc/)
    expect(
      await screen.findByRole("columnheader", { name: /Errors/ }),
    ).toHaveAttribute("aria-sort", "ascending")
  })

  it("asks for the default order when a link names a sort it does not offer", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?sort=name&order=sideways")

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    expect(listReads(calls)[0].toString()).toMatch(
      /sort=last_activity&order=desc/,
    )
  })

  it("shows each session's span count and sorts by it from the header label", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({
      traces: [traceSummary({ span_count: 1234 })],
    })

    renderPage(<SessionsPage />, "/traces?page=2")
    const sessions = await screen.findByRole("grid", { name: "Sessions" })
    const headers = within(sessions)
      .getAllByRole("columnheader")
      .map((header) => header.textContent)
    const spansAt = headers.indexOf("Spans, Recorded spans in this session.")
    expect(spansAt).toBe(headers.indexOf("Tokens") + 1)
    expect(headers[spansAt + 1]).toBe("Tags")
    expect(headers.filter((header) => header === "Total cost")).toHaveLength(1)
    expect(await within(sessions).findByText("1,234")).toBeInTheDocument()

    const spans = within(sessions).getByRole("columnheader", {
      name: "Spans, Recorded spans in this session.",
    })
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument()
    // The label is the tooltip's trigger; pressing it still sorts the column.
    await user.click(within(spans).getByText("Spans"))
    await vi.waitFor(() =>
      expect(listReads(calls).at(-1)?.toString()).toMatch(
        /skip=0.*sort=spans&order=desc/,
      ),
    )
    expect(spans).toHaveAttribute("aria-sort", "descending")

    await user.click(within(spans).getByText("Spans"))
    await vi.waitFor(() =>
      expect(listReads(calls).at(-1)?.get("order")).toBe("asc"),
    )
    expect(spans).toHaveAttribute("aria-sort", "ascending")
  })

  it("describes the span count header on keyboard focus and sorts from the keyboard", async () => {
    const user = userEvent.setup()
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces")
    const spans = await screen.findByRole("columnheader", { name: /^Spans/ })
    // A key press first, so react-aria counts the focus as keyboard focus.
    await user.keyboard("{Escape}")
    act(() => spans.focus())
    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "Recorded spans in this session.",
    )
    await user.keyboard("{Escape}")
    await waitFor(() => expect(screen.queryByRole("tooltip")).toBeNull())
    expect(spans).toHaveFocus()

    await user.keyboard("{ArrowLeft}{ArrowRight}")
    expect(spans).toHaveFocus()
    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "Recorded spans in this session.",
    )
    await user.keyboard("{Enter}")

    await vi.waitFor(() =>
      expect(listReads(calls).at(-1)?.toString()).toMatch(
        /sort=spans&order=desc/,
      ),
    )
  })

  it("reads a span count sort a link names", async () => {
    const { calls } = mockApi({ traces: [traceSummary()] })

    renderPage(<SessionsPage />, "/traces?sort=spans&order=asc")

    await vi.waitFor(() => expect(listReads(calls).length).toBeGreaterThan(0))
    expect(listReads(calls)[0].toString()).toMatch(/sort=spans&order=asc/)
    expect(
      await screen.findByRole("columnheader", { name: /^Spans/ }),
    ).toHaveAttribute("aria-sort", "ascending")
  })

  it("marks a session with a request served in a TEE", async () => {
    mockApi({
      traces: [
        traceSummary({ private: true }),
        traceSummary({ trace_id: "s-fedcba9876543210", harness: "codex" }),
      ],
    })

    renderPage(<SessionsPage />, "/traces")

    const markers = await screen.findAllByRole("img", {
      name: "TEE: attested enclave",
    })
    expect(markers).toHaveLength(1)
    expect(markers[0].closest("tr")).toHaveTextContent("claude-code")
  })

  it("moves between sessions with J and K and closes on Escape", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
      mockApi({
        traces: [
          traceSummary(),
          traceSummary({ trace_id: "s-fedcba9876543210", harness: "codex" }),
        ],
        traceDetail: traceDetail(),
      })

      renderPage(<SessionsPage />, "/traces")
      await openFirstSession(user)

      await user.keyboard("j")
      expect(
        await screen.findByRole("complementary", { name: "Trace codex" }),
      ).toBeInTheDocument()

      await user.keyboard("k")
      expect(
        await screen.findByRole("complementary", { name: "Trace claude-code" }),
      ).toBeInTheDocument()

      await user.keyboard("{Escape}")
      // The panel slides out before it is removed.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(250)
      })
      await waitFor(() =>
        expect(screen.queryByRole("complementary")).not.toBeInTheDocument(),
      )
    } finally {
      vi.useRealTimers()
    }
  })

  it("names the SDK that sent a session, with its version, in the panel", async () => {
    const user = userEvent.setup()
    const summary = traceSummary({
      harness: "openai",
      client_language: "python",
      client_version: "2.30.0",
    })
    mockApi({ traces: [summary], traceDetail: traceDetail({ summary }) })

    renderPage(<SessionsPage />, "/traces")
    const sessions = await screen.findByRole("grid", { name: "Sessions" })
    await user.click(
      await within(sessions).findByRole("row", { name: /openai/ }),
    )
    const peek = await screen.findByRole("complementary", {
      name: "Trace openai",
    })

    expect(await within(peek).findByText("openai 2.30.0")).toBeInTheDocument()
  })

  it("clears the span search on Escape and leaves the panel open", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
      mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

      renderPage(<SessionsPage />, "/traces")
      const peek = await openFirstSession(user)
      const search = await within(peek).findByRole("searchbox", {
        name: "Search spans",
      })
      await user.type(search, "Bash")
      expect(
        within(peek).getByRole("list", { name: "Search results" }),
      ).toBeInTheDocument()

      await user.keyboard("{Escape}")
      await act(async () => {
        await vi.advanceTimersByTimeAsync(300)
      })

      expect(search).toHaveValue("")
      expect(
        within(peek).getByRole("list", { name: "Spans" }),
      ).toBeInTheDocument()
      expect(
        screen.getByRole("complementary", { name: "Trace claude-code" }),
      ).toBeInTheDocument()
    } finally {
      vi.useRealTimers()
    }
  })

  it("hides a span's children when it is collapsed", async () => {
    const user = userEvent.setup()
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)
    const tree = await within(peek).findByRole("list", { name: "Spans" })
    expect(
      within(tree).getByRole("button", { name: /^Tool, Bash/ }),
    ).toBeInTheDocument()

    // The first request is the parent of the Bash call.
    await user.click(
      within(tree).getAllByRole("button", { name: "Collapse" })[0],
    )

    expect(
      within(tree).queryByRole("button", { name: /^Tool, Bash/ }),
    ).not.toBeInTheDocument()
    expect(
      within(tree).getByRole("button", { name: "Expand" }),
    ).toHaveAttribute("aria-expanded", "false")
  })

  it("collapses a focused open span on ArrowLeft", async () => {
    const user = userEvent.setup()
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)
    const tree = await within(peek).findByRole("list", { name: "Spans" })
    const [request] = within(tree).getAllByRole("button", {
      name: /^Span, Request/,
    })

    // Focused rather than clicked: a click also opens the span, and below md
    // that moves focus to the Back control.
    act(() => request.focus())
    await user.keyboard("{ArrowLeft}")

    expect(
      within(tree).queryByRole("button", { name: /^Tool, Bash/ }),
    ).not.toBeInTheDocument()
    expect(request).toHaveFocus()
  })

  it("draws the session as the timeline's first row and zooms it", async () => {
    const user = userEvent.setup()
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)
    await user.click(
      await within(peek).findByRole("radio", { name: "Timeline" }),
    )

    const timeline = within(peek).getByRole("list", { name: "Timeline" })
    // The duration the tree gives the same session, not seconds past a minute.
    expect(within(timeline).getAllByRole("button")[0]).toHaveAccessibleName(
      "Trace, claude-code, 1m 10s",
    )
    const zoomOut = within(peek).getByRole("button", { name: "Zoom out" })
    expect(zoomOut).toBeDisabled()

    await user.click(within(peek).getByRole("button", { name: "Zoom in" }))

    expect(zoomOut).toBeEnabled()
  })

  it("offers Formatted and Raw only where stored content reads differently in each", async () => {
    const user = userEvent.setup()
    mockApi({
      traces: [traceSummary()],
      traceDetail: traceDetail({
        spans: traceDetail().spans.map((span) =>
          span.span_id === "call-toolu_1"
            ? { ...span, content: { "tool.output": '{"files": 3}' } }
            : span,
        ),
      }),
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)
    const format = () =>
      within(peek).queryByRole("radiogroup", { name: "Format" })

    // A model request keeps no content, so there is nothing to reformat.
    const [call] = await within(peek).findAllByRole("button", {
      name: /^Model request, gpt-5/,
    })
    await user.click(call)
    expect(format()).not.toBeInTheDocument()

    // What the tool returned is JSON kept as a string.
    await user.click(within(peek).getByRole("button", { name: /^Tool, Bash/ }))
    expect(format()).toBeInTheDocument()

    await user.click(within(peek).getByRole("button", { name: "Attributes" }))
    expect(format()).not.toBeInTheDocument()

    await user.click(within(peek).getByRole("button", { name: "Log view" }))
    expect(format()).toBeInTheDocument()
  })

  it("offers no switch for content that reads the same either way", async () => {
    const user = userEvent.setup()
    mockApi({
      traces: [traceSummary()],
      traceDetail: traceDetail({
        spans: traceDetail().spans.map((span) =>
          span.span_id === "call-toolu_1"
            ? { ...span, content: { command: "pytest -x" } }
            : span,
        ),
      }),
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)

    await user.click(
      await within(peek).findByRole("button", { name: /^Tool, Bash/ }),
    )
    expect(within(peek).getByText('"pytest -x"')).toBeInTheDocument()
    expect(
      within(peek).queryByRole("radiogroup", { name: "Format" }),
    ).not.toBeInTheDocument()

    await user.click(within(peek).getByRole("button", { name: "Log view" }))
    expect(
      within(peek).queryByRole("radiogroup", { name: "Format" }),
    ).not.toBeInTheDocument()
  })

  it("says when the log's search matches no span", async () => {
    const user = userEvent.setup()
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)
    await user.click(
      await within(peek).findByRole("button", { name: "Log view" }),
    )
    await user.type(
      within(peek).getByRole("searchbox", { name: "Search spans" }),
      "zzzz",
    )

    expect(
      within(peek).getByText("No spans match this search."),
    ).toBeInTheDocument()
  })

  it("names a model request's model once, and a session's models by count", async () => {
    const user = userEvent.setup()
    mockApi({
      traces: [traceSummary()],
      traceDetail: traceDetail({
        spans: traceDetail().spans.map((span) =>
          span.span_id === "llm-2" ? { ...span, model: "claude-opus" } : span,
        ),
      }),
    })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)

    expect(
      await within(peek).findByRole("button", { name: "2 models" }),
    ).toBeInTheDocument()

    await user.click(
      within(peek).getByRole("button", { name: /^Model request, gpt-5/ }),
    )
    const heading = within(peek).getByRole("heading", { name: "gpt-5" })
    const header = heading.parentElement?.parentElement as HTMLElement
    expect(within(header).getAllByText("gpt-5")).toHaveLength(1)
  })

  it("says when no span matches the search", async () => {
    const user = userEvent.setup()
    mockApi({ traces: [traceSummary()], traceDetail: traceDetail() })

    renderPage(<SessionsPage />, "/traces")
    const peek = await openFirstSession(user)
    await user.type(
      await within(peek).findByRole("searchbox", { name: "Search spans" }),
      "nothing-like-this",
    )

    expect(
      within(peek).getByText("No spans match this search."),
    ).toBeInTheDocument()
  })
})
