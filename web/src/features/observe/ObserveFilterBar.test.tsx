import { useLocation } from "@tanstack/react-router"
import { cleanup, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useEffect } from "react"
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  UserColumnProvider,
  useUserColumnState,
} from "@/features/users/UserColumnContext"
import { API_ROOT } from "@/shared/api/client"
import { localMidnightIso } from "@/shared/helpers/timeRange"
import {
  entry,
  jsonResponse,
  mockApi,
  operatorContext,
  renderPage,
} from "@/tests/activity"
import { organizationMember } from "@/tests/fixtures"
import { pickOption, selectTrigger } from "@/tests/select"
import { ObserveFilterBar } from "./ObserveFilterBar"
import type { ObserveView } from "./observeSearch"

// Two members, so the bar offers its User picker; a test about a solo
// workspace passes its own roster.
const TEAM = [
  organizationMember(),
  organizationMember({
    organization_member_id: "22222222-2222-2222-2222-222222222223",
    user_id: "44444444-4444-4444-4444-444444444444",
    attribution_user_id: "44444444-4444-4444-4444-444444444444",
    full_name: "Second",
  }),
]

function mockTeamApi(opts: Parameters<typeof mockApi>[0] = {}) {
  return mockApi({ members: TEAM, ...opts })
}

afterEach(() => {
  vi.restoreAllMocks()
})

function UrlProbe() {
  const { searchStr } = useLocation()
  return <output aria-label="Search in the URL">{searchStr}</output>
}

function ReportsUserColumn() {
  const report = useUserColumnState()?.report
  useEffect(() => report?.(true), [report])
  return null
}

const PATHS: Record<ObserveView, string> = {
  usage: "/",
  requests: "/requests",
  sessions: "/traces",
}

async function renderBar(view: ObserveView, search = "") {
  renderPage(
    <>
      <ObserveFilterBar view={view} />
      <UrlProbe />
    </>,
    `${PATHS[view]}${search}`,
  )
  await screen.findByText("Time range")
  // The User picker's slot is held until the roster has been read.
  await waitFor(() => expect(document.querySelector("[inert]")).toBeNull())
}

// The pickers read their options only once a menu opens, so a test about those
// reads opens each one first: the last rendered bar's, where a test renders two.
async function openPickers(view: ObserveView) {
  const user = userEvent.setup()
  const last = (elements: HTMLElement[]) => elements[elements.length - 1]
  for (const name of ["Model", "API key"]) {
    await user.click(last(screen.getAllByRole("combobox", { name })))
    await user.keyboard("{Escape}")
  }
  if (view === "requests") {
    await user.click(
      last(
        screen.getAllByRole("button", {
          name: (name) => name === "Provider" || name.endsWith(" Provider"),
        }),
      ),
    )
    await user.keyboard("{Escape}")
  }
}

// By element rather than role: an open picker hides everything outside its
// popover from the accessibility tree.
const urlParams = () =>
  new URLSearchParams(document.querySelector("output")?.textContent ?? "")

const summaryReads = (calls: ReturnType<typeof mockApi>["calls"]) =>
  calls
    .filter((call) => call.url.includes("/usage/summary"))
    .map((call) => new URL(call.url, "http://localhost"))

const reading = (
  calls: ReturnType<typeof mockApi>["calls"],
  dimension: string,
) => summaryReads(calls).find((url) => url.search.includes(dimension))

const HOUR_MS = 3_600_000
const startAge = (url: URL | undefined) =>
  Date.now() - Date.parse(url?.searchParams.get("start_date") ?? "")

describe("ObserveFilterBar options", () => {
  it("reads each view's own window", async () => {
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?range=7d")
    await openPickers("requests")

    await waitFor(() => expect(reading(calls, "user")).toBeDefined())
    expect(startAge(reading(calls, "model"))).toBeGreaterThan(167 * HOUR_MS)
    expect(startAge(reading(calls, "model"))).toBeLessThan(169 * HOUR_MS)
    expect(startAge(reading(calls, "user"))).toBeGreaterThan(167 * HOUR_MS)
  })

  it("opens Usage on its 30 days and Sessions on 24 hours", async () => {
    const charts = mockTeamApi({ rows: [entry()] })
    await renderBar("usage")
    await openPickers("usage")
    await waitFor(() => expect(reading(charts.calls, "user")).toBeDefined())
    expect(startAge(reading(charts.calls, "user"))).toBeGreaterThan(
      719 * HOUR_MS,
    )

    const sessions = mockTeamApi({ rows: [entry()] })
    await renderBar("sessions")
    await openPickers("sessions")
    await waitFor(() => expect(reading(sessions.calls, "user")).toBeDefined())
    expect(startAge(reading(sessions.calls, "user"))).toBeLessThan(25 * HOUR_MS)
  })

  it("prefers explicit bounds to the range", async () => {
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar(
      "requests",
      "?range=7d&start_date=2026-10-01T00:00:00.000Z&end_date=2026-10-02T00:00:00.000Z",
    )
    await openPickers("requests")

    await waitFor(() => expect(reading(calls, "user")).toBeDefined())
    const read = reading(calls, "user")
    expect(read?.searchParams.get("start_date")).toBe(
      "2026-10-01T00:00:00.000Z",
    )
    expect(read?.searchParams.get("end_date")).toBe("2026-10-02T00:00:00.000Z")
  })

  it("reads the deployment's usage for an operator and the organization's otherwise", async () => {
    const operator = mockTeamApi({ rows: [entry()], deploymentOperator: true })
    await renderBar("requests")
    await openPickers("requests")
    await waitFor(() => expect(reading(operator.calls, "user")).toBeDefined())
    expect(reading(operator.calls, "user")?.pathname).toBe(
      `${API_ROOT}/usage/summary`,
    )

    const member = mockTeamApi({ rows: [entry()], deploymentOperator: false })
    await renderBar("requests")
    await openPickers("requests")
    await waitFor(() => expect(reading(member.calls, "user")).toBeDefined())
    expect(reading(member.calls, "user")?.pathname).toBe(
      `${API_ROOT}/organizations/me/usage/summary`,
    )
  })

  it("offers only users in the member’s usage summary, even with a full roster", async () => {
    const user = userEvent.setup()
    mockTeamApi({
      deploymentOperator: false,
      role: "member",
      users: ["alice"],
      members: [
        organizationMember({
          attribution_user_id: "alice",
          full_name: "Alice Smith",
        }),
        organizationMember({
          attribution_user_id: "bob",
          full_name: "Bob Green",
        }),
      ],
    })
    await renderBar("sessions")
    await user.click(screen.getByRole("combobox", { name: "User" }))
    expect(
      await screen.findByRole("option", { name: /Alice Smith/ }),
    ).toBeVisible()
    expect(screen.queryByRole("option", { name: /Bob Green|bob/ })).toBeNull()
  })

  it("scopes the reads to the selected workspace", async () => {
    const { calls, mock } = mockTeamApi({ rows: [entry()] })
    const answer = mock.getMockImplementation() as typeof fetch
    mock.mockImplementation(async (input, init) =>
      String(input).endsWith(`${API_ROOT}/organizations/me`)
        ? jsonResponse({
            ...(await operatorContext().json()),
            workspaces: [
              {
                workspace_id: "ws-1",
                name: "Platform team",
                role: "owner",
                inherited: false,
              },
            ],
          })
        : answer(input, init),
    )
    await renderBar("requests")
    await openPickers("requests")

    await waitFor(() =>
      expect(
        summaryReads(calls).some(
          (url) => url.searchParams.get("workspace_id") === "ws-1",
        ),
      ).toBe(true),
    )
  })

  it("leaves each picker's own filter out of its list", async () => {
    // The model list stays narrowed by the user and key, and the user and key
    // lists by the model, but none by itself, or a picked value would be the
    // only one left on offer.
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?model=gpt-4o&user_id=alice&api_key_id=key-1")
    await openPickers("requests")

    await waitFor(() => expect(reading(calls, "user")).toBeDefined())
    const model = reading(calls, "dimensions=model")
    expect(model?.searchParams.getAll("user_id")).toEqual(["alice"])
    expect(model?.searchParams.getAll("api_key_id")).toEqual(["key-1"])
    expect(model?.searchParams.has("model")).toBe(false)

    const entities = reading(calls, "dimensions=user")
    expect(entities?.searchParams.getAll("model")).toEqual(["gpt-4o"])
    expect(entities?.searchParams.has("user_id")).toBe(false)
    expect(entities?.searchParams.has("api_key_id")).toBe(false)
  })

  it("reads no options until a picker opens", async () => {
    const user = userEvent.setup()
    const { calls } = mockTeamApi({ rows: [entry({ model: "claude-x" })] })
    await renderBar("requests")

    expect(summaryReads(calls)).toEqual([])
    await user.click(screen.getByRole("combobox", { name: "Model" }))
    expect(
      await screen.findByRole("option", { name: "claude-x" }),
    ).toBeInTheDocument()
    expect(reading(calls, "dimensions=model")).toBeDefined()
    expect(reading(calls, "dimensions=user")).toBeUndefined()
    expect(reading(calls, "dimensions=provider")).toBeUndefined()
  })

  it("reads the people and keys at once when a chip needs their names", async () => {
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?api_key_id=key-1")

    await waitFor(() => expect(reading(calls, "dimensions=user")).toBeDefined())
    expect(reading(calls, "dimensions=model")).toBeUndefined()
  })

  it("lists the models and users of the window", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry({ model: "claude-x" })] })
    await renderBar("requests")

    await user.click(screen.getByRole("combobox", { name: "Model" }))
    expect(
      await screen.findByRole("option", { name: "claude-x" }),
    ).toBeInTheDocument()
  })
})

describe("ObserveFilterBar writing the URL", () => {
  it("adds a picked value and returns to the first page", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?user_id=alice&page=3")

    await user.click(screen.getByRole("combobox", { name: "User" }))
    await user.click(await screen.findByRole("option", { name: /bob/ }))

    await waitFor(() =>
      expect(urlParams().getAll("user_id")).toEqual(["alice", "bob"]),
    )
    expect(urlParams().has("page")).toBe(false)
  })

  it("takes a free-text model on Enter", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar("requests")

    const input = screen.getByRole("combobox", { name: "Model" })
    await user.click(input)
    await user.type(input, "some-unlisted-model")
    await user.keyboard("{Enter}")

    await waitFor(() =>
      expect(urlParams().getAll("model")).toEqual(["some-unlisted-model"]),
    )
  })

  it("writes the status and returns to the first page", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?page=2")

    await pickOption(user, "Status", "Error")

    await waitFor(() => expect(urlParams().get("status")).toBe("error"))
    expect(urlParams().has("page")).toBe(false)
  })

  it("names a status the URL invented rather than react-aria's placeholder", async () => {
    mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?status=bogus")

    await waitFor(() =>
      expect(selectTrigger("Status")).toHaveTextContent("bogus"),
    )
    expect(selectTrigger("Status")).not.toHaveTextContent("Select an item")
  })
})

describe("ObserveFilterBar time range", () => {
  it("names each view's default window", async () => {
    mockTeamApi({ rows: [entry()] })
    await renderBar("usage")
    await waitFor(() =>
      expect(selectTrigger("Time range")).toHaveTextContent("30d"),
    )
  })

  it("writes a preset and drops explicit bounds", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar(
      "requests",
      "?start_date=2026-01-01T00:00:00Z&end_date=2026-01-02T00:00:00Z&page=2",
    )
    expect(selectTrigger("Time range")).toHaveTextContent("Custom")

    await pickOption(user, "Time range", "7d")

    await waitFor(() => expect(urlParams().get("range")).toBe("7d"))
    expect(urlParams().has("start_date")).toBe(false)
    expect(urlParams().has("end_date")).toBe(false)
    expect(urlParams().has("page")).toBe(false)
  })

  it("remembers a preset picked on either view, never a custom window or Usage's range", async () => {
    const user = userEvent.setup()
    mockApi({ rows: [entry()] })
    localStorage.clear()

    await renderBar("requests")
    await pickOption(user, "Time range", "7d")
    await waitFor(() => expect(urlParams().get("range")).toBe("7d"))
    expect(localStorage.getItem("otari.observe.range")).toBe("7d")

    cleanup()
    await renderBar("sessions")
    await pickOption(user, "Time range", "30d")
    await waitFor(() => expect(urlParams().get("range")).toBe("30d"))
    expect(localStorage.getItem("otari.observe.range")).toBe("30d")

    cleanup()
    await renderBar("usage")
    await pickOption(user, "Time range", "90d")
    await waitFor(() => expect(urlParams().get("range")).toBe("90d"))
    expect(localStorage.getItem("otari.observe.range")).toBe("30d")
  })

  it("remembers picking the default too", async () => {
    const user = userEvent.setup()
    mockApi({ rows: [entry()] })
    localStorage.setItem("otari.observe.range", "7d")

    await renderBar("requests", "?range=7d")
    await pickOption(user, "Time range", "24h")

    await waitFor(() => expect(urlParams().get("range")).toBe("24h"))
    expect(localStorage.getItem("otari.observe.range")).toBe("24h")
  })

  it("still switches the range when storage is blocked", async () => {
    const user = userEvent.setup()
    mockApi({ rows: [entry()] })
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError")
    })

    await renderBar("requests")
    await pickOption(user, "Time range", "7d")

    await waitFor(() => expect(urlParams().get("range")).toBe("7d"))
  })

  it("offers Today on Usage as the local day so far", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar("usage", "?range=7d")

    await pickOption(user, "Time range", "Today")

    await waitFor(() =>
      expect(urlParams().get("start_date")).toBe(localMidnightIso()),
    )
    expect(urlParams().has("range")).toBe(false)
    expect(selectTrigger("Time range")).toHaveTextContent("Today")
  })
})

describe("ObserveFilterBar chips", () => {
  it("shows a chip for every applied filter, each clearing only itself", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar(
      "requests",
      "?user_id=alice&user_id=bob&model=gpt-4o&api_key_id=key-1&status=error&page=2",
    )

    for (const name of [
      "Remove User filter alice",
      "Remove User filter bob",
      "Remove Model filter gpt-4o",
      "Remove API key filter key-1",
      "Remove Status filter",
    ]) {
      expect(screen.getByRole("button", { name })).toBeInTheDocument()
    }

    await user.click(
      screen.getByRole("button", { name: "Remove User filter alice" }),
    )

    await waitFor(() => expect(urlParams().getAll("user_id")).toEqual(["bob"]))
    expect(urlParams().getAll("model")).toEqual(["gpt-4o"])
    expect(urlParams().get("status")).toBe("error")
    expect(urlParams().has("page")).toBe(false)
  })

  it("clears every shared filter at once and leaves the window alone", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar(
      "requests",
      "?range=7d&user_id=alice&model=gpt-4o&api_key_id=key-1&status=error",
    )

    await user.click(screen.getByRole("button", { name: "Clear all" }))

    await waitFor(() => expect(urlParams().has("model")).toBe(false))
    expect(urlParams().has("user_id")).toBe(false)
    expect(urlParams().has("api_key_id")).toBe(false)
    expect(urlParams().has("status")).toBe(false)
    expect(urlParams().get("range")).toBe("7d")
  })

  it("offers no Clear all while nothing is applied", async () => {
    mockTeamApi({ rows: [entry()] })
    await renderBar("requests")

    expect(
      screen.queryByRole("button", { name: "Clear all" }),
    ).not.toBeInTheDocument()
  })
})

describe("ObserveFilterBar provider", () => {
  it("offers the window's providers by name on Requests and writes the id", async () => {
    const user = userEvent.setup()
    const { calls } = mockTeamApi({
      rows: [
        entry({ id: "a", provider: "anthropic" }),
        entry({ id: "b", provider: "openai" }),
        entry({ id: "c", provider: null }),
      ],
    })
    await renderBar("requests", "?page=2")
    await openPickers("requests")

    await waitFor(() =>
      expect(reading(calls, "dimensions=provider")).toBeDefined(),
    )
    await pickOption(user, "Provider", "Anthropic")

    await waitFor(() => expect(urlParams().get("provider")).toBe("anthropic"))
    expect(urlParams().has("page")).toBe(false)
  })

  it("names a linked provider and clears it from its chip", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry({ provider: "openai" })] })
    await renderBar("requests", "?provider=gemini&model=gpt-4o")

    expect(selectTrigger("Provider")).toHaveTextContent("Google Gemini")
    await user.click(
      screen.getByRole("button", { name: "Remove Provider filter" }),
    )

    await waitFor(() => expect(urlParams().has("provider")).toBe(false))
    expect(urlParams().getAll("model")).toEqual(["gpt-4o"])
  })

  it("is cleared with the rest", async () => {
    const user = userEvent.setup()
    mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?provider=openai&status=error")

    await user.click(screen.getByRole("button", { name: "Clear all" }))

    await waitFor(() => expect(urlParams().has("provider")).toBe(false))
    expect(urlParams().has("status")).toBe(false)
  })

  it("narrows the model list by the provider, and the provider list by the model", async () => {
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?provider=openai&model=gpt-4o")
    await openPickers("requests")

    await waitFor(() =>
      expect(reading(calls, "dimensions=provider")).toBeDefined(),
    )
    const models = reading(calls, "dimensions=model")
    expect(models?.searchParams.get("provider")).toBe("openai")
    expect(models?.searchParams.has("model")).toBe(false)
    const providers = reading(calls, "dimensions=provider")
    expect(providers?.searchParams.getAll("model")).toEqual(["gpt-4o"])
    expect(providers?.searchParams.has("provider")).toBe(false)
  })

  it("is not offered where it cannot apply, and a linked one says so", async () => {
    const user = userEvent.setup()
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("sessions", "?provider=openai")
    await openPickers("sessions")

    await waitFor(() =>
      expect(reading(calls, "dimensions=model")).toBeDefined(),
    )
    expect(
      screen.queryByRole("button", {
        name: (name) => name === "Provider" || name.endsWith(" Provider"),
      }),
    ).toBeNull()
    expect(reading(calls, "dimensions=provider")).toBeUndefined()
    expect(
      reading(calls, "dimensions=model")?.searchParams.has("provider"),
    ).toBe(false)
    expect(
      screen.getByText("OpenAI (not applied to sessions)"),
    ).toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: "Clear all" }))
    await waitFor(() => expect(urlParams().has("provider")).toBe(false))
  })
})

describe("ObserveFilterBar status by view", () => {
  it("applies every status to Requests", async () => {
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("requests", "?status=absorbed")
    await openPickers("requests")

    expect(
      screen.getByRole("button", { name: "Remove Status filter" }),
    ).toBeInTheDocument()
    await waitFor(() => expect(reading(calls, "user")).toBeDefined())
    expect(reading(calls, "user")?.searchParams.get("status")).toBe("absorbed")
  })

  it("applies an outcome to Sessions", async () => {
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("sessions", "?status=error")
    await openPickers("sessions")

    await waitFor(() => expect(reading(calls, "user")).toBeDefined())
    expect(reading(calls, "user")?.searchParams.get("status")).toBe("error")
    expect(screen.queryByText(/not applied/)).not.toBeInTheDocument()
  })

  it("reads a status with no session meaning as not applied, and still removable", async () => {
    const user = userEvent.setup()
    const { calls } = mockTeamApi({ rows: [entry()] })
    await renderBar("sessions", "?status=absorbed")
    await openPickers("sessions")

    expect(
      await screen.findByText(/absorbed \(not applied to sessions\)/),
    ).toBeInTheDocument()
    await waitFor(() => expect(reading(calls, "user")).toBeDefined())
    expect(reading(calls, "user")?.searchParams.has("status")).toBe(false)

    await user.click(
      screen.getByRole("button", { name: "Remove Status filter" }),
    )
    await waitFor(() => expect(urlParams().has("status")).toBe(false))
  })

  it("offers Usage no status control, and reads one it was handed as not applied", async () => {
    mockTeamApi({ rows: [entry()] })
    await renderBar("usage", "?status=error")

    expect(
      await screen.findByText(/error \(not applied to usage\)/),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /Status$/ }),
    ).not.toBeInTheDocument()
  })
})

describe("ObserveFilterBar User picker", () => {
  const solo = [organizationMember()]

  it("is left out for one member", async () => {
    mockApi({ members: solo, deploymentOperator: false })
    await renderBar("sessions")
    expect(screen.queryByRole("combobox", { name: "User" })).toBeNull()
    expect(screen.getByRole("combobox", { name: "Model" })).toBeVisible()
  })

  it("is offered for two members", async () => {
    mockTeamApi()
    await renderBar("sessions")
    expect(screen.getByRole("combobox", { name: "User" })).toBeVisible()
  })

  it("is offered to a deployment operator alone in their organization", async () => {
    mockApi({ members: solo, deploymentOperator: true })
    await renderBar("sessions")
    expect(screen.getByRole("combobox", { name: "User" })).toBeVisible()
  })

  it("is offered when the roster cannot be read", async () => {
    const { mock } = mockApi({})
    const answer = mock.getMockImplementation() as typeof fetch
    mock.mockImplementation(async (input, init) =>
      /\/organizations\/me\/members/.test(String(input))
        ? jsonResponse({ detail: "no" }, 403)
        : answer(input, init),
    )
    await renderBar("sessions")
    expect(screen.getByRole("combobox", { name: "User" })).toBeVisible()
  })

  it("draws the solo layout until the roster says there is a team", async () => {
    const { mock } = mockApi({ members: TEAM, deploymentOperator: false })
    const answer = mock.getMockImplementation() as typeof fetch
    let release: () => void = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    mock.mockImplementation(async (input, init) => {
      if (/\/organizations\/me\/members/.test(String(input))) await held
      return answer(input, init)
    })
    renderPage(<ObserveFilterBar view="sessions" />, "/traces")

    await screen.findByRole("combobox", { name: "Model" })
    expect(screen.queryByRole("combobox", { name: "User" })).toBeNull()
    expect(document.querySelector("[inert]")).toBeNull()
    release()
    expect(await screen.findByRole("combobox", { name: "User" })).toBeVisible()
  })

  it("is offered to one member when the table beside it draws a User column", async () => {
    mockApi({ members: solo, deploymentOperator: false })
    renderPage(
      <UserColumnProvider>
        <ObserveFilterBar view="sessions" />
        <ReportsUserColumn />
      </UserColumnProvider>,
      "/traces",
    )
    expect(await screen.findByRole("combobox", { name: "User" })).toBeVisible()
  })

  it("reads no window of users to decide", async () => {
    const { calls } = mockApi({ members: solo, deploymentOperator: false })
    await renderBar("sessions")
    expect(summaryReads(calls)).toHaveLength(0)
  })

  it("is not drawn under scope=mine, whoever is on the roster", async () => {
    mockTeamApi({ callerId: "33333333-3333-3333-3333-333333333333" })
    await renderBar("sessions", "?scope=mine")
    expect(screen.queryByRole("combobox", { name: "User" })).toBeNull()
  })

  it("keeps a user filter from the URL as a removable chip for one member", async () => {
    mockApi({ members: solo, deploymentOperator: false })
    await renderBar("sessions", "?user_id=gone-user")
    expect(screen.queryByRole("combobox", { name: "User" })).toBeNull()
    expect(
      screen.getByRole("button", { name: /Remove User filter/ }),
    ).toBeVisible()
  })
})
