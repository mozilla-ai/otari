import { Outlet } from "@tanstack/react-router"
import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import type {
  OrganizationMember,
  OwnSpendCeiling,
  UsageGroupRow,
  UsageSummary,
  WorkspaceActivation,
  WorkspaceBudgetDefault,
} from "@/client"
import { MemberHome } from "@/features/home/MemberHome"
import { API_ROOT } from "@/shared/api/client"
import { formatUsd } from "@/shared/helpers/format"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  apiKey,
  bootstrap,
  organizationContext,
  organizationMember,
  ownSpendCeiling,
  SURFACES,
  usageTotals,
  workspaceActivation,
  workspaceBudgetDefault,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { LocationProbe, renderWithRouter } from "@/tests/router"
import { findRowMenuItem } from "@/tests/rowMenu"

const PLATFORM = "ws-platform"

const WEI = organizationMember({
  organization_member_id: "om-wei",
  user_id: "login-wei",
  attribution_user_id: "user-wei",
  full_name: "Wei Zhang",
  role: "member",
  workspaces: [
    {
      workspace_id: PLATFORM,
      workspace_member_id: "wm-wei",
      workspace_name: "Platform",
      role: "member",
      ceiling: { id: "c-wei", budget_id: "b-weekly", max_budget: 40 },
    },
  ],
})

const AS_WEI = organizationContext({
  role: "member",
  organization_member_id: "om-wei",
  caller: {
    user_id: "login-wei",
    email: null,
    full_name: "Wei Zhang",
    has_password: true,
    claims_deployment: false,
    signs_in_with_a_provider: false,
  },
  deployment_operator: false,
})

/** $40 a week for each person in Platform, which Wei's ceiling is drawn from. */
const WEEKLY = workspaceBudgetDefault({
  workspace_id: PLATFORM,
  budget_id: "b-weekly",
  max_budget: 40,
  budget_duration_sec: null,
  reset_alignment: "calendar_week",
})

function summary(
  start: string,
  cost: number,
  {
    hosted = 0,
    cached = 0,
    requests = 1,
  }: { hosted?: number; cached?: number; requests?: number } = {},
): UsageSummary {
  return {
    // As the server writes it back, not as it was asked.
    start_date: new Date(start).toISOString().replace(".000Z", "+00:00"),
    end_date: new Date().toISOString(),
    bucket: "day",
    totals: usageTotals({
      cost,
      request_count: requests,
      deployment_paid_cost: hosted,
    }),
    series: cached
      ? [0, 1].map((hour) => ({
          bucket_start: new Date(Date.now() - hour * 3600e3).toISOString(),
          cache_read_tokens: cached / 2,
          cache_write_tokens: 0,
          cost: cost / 2,
          errors: 0,
          input_tokens: 500,
          output_tokens: 100,
          requests: 1,
          tokens: 600,
        }))
      : [],
    by_api_key: [],
    by_endpoint: [],
    by_model: [],
    by_provider: [],
    by_source: [],
    by_source_label: [],
    by_tag: [],
    by_tool: [],
    by_user: [],
    errors_by_status_code: [],
  }
}

/** Wei's one key, with spend on it this month. */
const LAPTOP = apiKey({
  id: "k-laptop",
  key_name: "laptop",
  user_id: "user-wei",
  workspace_id: PLATFORM,
})

/**
 * Wei's Home on the default window. The window's summary says `windowCost`;
 * one read from any other start says `periodCost`. Returns every URL the page
 * asked.
 */
async function renderMemberHome({
  windowCost,
  periodCost,
  member = WEI,
  defaults = [WEEKLY],
  hasTraces = false,
  recordsNoSessions = false,
  requests = 1,
  keysStatus,
  url = "/",
  byModel = [],
  hosted = 0,
  cached = 0,
  firstRun,
  own = [],
}: {
  windowCost: number
  periodCost: number
  member?: OrganizationMember
  defaults?: WorkspaceBudgetDefault[]
  /** Whether the deployment captures sessions, as its bootstrap says. */
  hasTraces?: boolean
  /** A first run on a deployment that captures none. */
  recordsNoSessions?: boolean
  /** How many requests the window's summary counts. */
  requests?: number
  /** Makes reading the caller's keys answer this status. */
  keysStatus?: number
  /** Where the page opens, query string included. */
  url?: string
  /** The window's spend by model id. */
  byModel?: UsageGroupRow[]
  /** The window's deployment-paid cost. */
  hosted?: number
  /** The window's input tokens read from cache, of 1,000. */
  cached?: number
  /**
   * Wei in Platform with no key and no session yet, and what the setup guide's
   * reads answer: the server's offer (`"pending"` never answers) and the
   * models Wei may call, and the requests Wei's other workspaces have served.
   */
  firstRun?: {
    activation: WorkspaceActivation | "pending"
    models: string[]
    elsewhere?: number
  }
  /** The ceilings on Wei, or a read of them that fails. */
  own?: OwnSpendCeiling[] | "error"
}): Promise<URL[]> {
  const asked: URL[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    asked.push(new URL(String(input), "http://test"))
    const [path = "", search] = String(input).slice(API_ROOT.length).split("?")
    const query = new URLSearchParams(search)
    switch (path) {
      case "/organizations/me":
        return Response.json(
          firstRun
            ? {
                ...AS_WEI,
                workspace_memberships: [
                  { workspace_id: PLATFORM, name: "Platform", role: "member" },
                ],
                workspaces: [
                  {
                    workspace_id: PLATFORM,
                    name: "Platform",
                    role: "member",
                    inherited: false,
                  },
                ],
              }
            : AS_WEI,
        )
      case "/organizations/me/usage/count":
        return Response.json({
          total: query.has("endpoint") ? 0 : (firstRun?.elsewhere ?? 0),
        })
      case `/workspaces/${PLATFORM}/activation`:
        return firstRun?.activation === "pending"
          ? new Promise<Response>(() => {})
          : Response.json(firstRun?.activation ?? {})
      case "/models":
        return Response.json({
          object: "list",
          data: (firstRun?.models ?? []).map((id) => ({
            id,
            object: "model",
            created: 0,
            owned_by: "openai",
          })),
        })
      case "/organizations/me/spend-ceilings/mine":
        return own === "error"
          ? Response.json({ detail: "boom" }, { status: 500 })
          : Response.json({ data: own, count: own.length })
      case "/organizations/me/members":
        return Response.json({ data: [member], count: 1 })
      case `/workspaces/${PLATFORM}/member-budget-policies`:
        return Response.json({ data: defaults, count: defaults.length })
      case "/organizations/me/keys":
        if (keysStatus) {
          return Response.json({ detail: "boom" }, { status: keysStatus })
        }
        return Response.json(firstRun ? [] : [LAPTOP])
      case "/organizations/me/traces/count":
        return Response.json({ count: firstRun ? 0 : 3 })
      case "/organizations/me/usage/cost":
        return Response.json({ cost: 0 })
      case "/organizations/me/usage/summary": {
        const start = query.get("start_date") ?? ""
        const isWindow =
          query.has("end_date") ||
          query.getAll("dimensions").some((one) => one !== "none")
        return Response.json({
          ...summary(
            start,
            isWindow ? windowCost : periodCost,
            isWindow ? { hosted, cached, requests } : { requests },
          ),
          by_api_key: [
            {
              key: LAPTOP.id,
              label: "laptop",
              cost: 2,
              requests: 3,
              tokens: 900,
              is_other: false,
            },
          ],
          // Asked by a provider row, for its top model; else the window's.
          by_model: query.has("provider")
            ? [
                {
                  key: "claude-sonnet-5",
                  label: null,
                  cost: 1.5,
                  requests: 2,
                  tokens: 600,
                  is_other: false,
                },
              ]
            : byModel,
          by_provider: [
            {
              key: "anthropic",
              label: null,
              cost: 1.5,
              requests: 2,
              tokens: 600,
              is_other: false,
            },
            {
              key: null,
              label: null,
              cost: 0.5,
              requests: 1,
              tokens: 300,
              is_other: false,
            },
          ],
        })
      }
      default:
        return Response.json({ data: [], count: 0 })
    }
  })
  await renderWithRouter(
    <MemberHome workspaceId={PLATFORM} workspace="Platform" />,
    {
      url,
      routes: [
        { path: "/requests", element: <LocationProbe /> },
        { path: "/traces", element: <LocationProbe /> },
      ],
      shell: (
        <Provider>
          <DeploymentProvider
            value={bootstrap(
              hasTraces || (firstRun && !recordsNoSessions)
                ? { surfaces: [...SURFACES, "traces"] }
                : {},
            )}
          >
            <SelectedWorkspaceProvider>
              <Outlet />
            </SelectedWorkspaceProvider>
          </DeploymentProvider>
        </Provider>
      ),
    },
  )
  return asked
}

describe("MemberHome, on a first run", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  const FIRST_RUN = "Start your first agent"

  it("holds its first-run band back while the setup guide is offered", async () => {
    const asked = await renderMemberHome({
      windowCost: 0,
      periodCost: 0,
      firstRun: {
        activation: workspaceActivation(),
        models: ["openai:gpt-4o-mini"],
      },
    })

    await vi.waitFor(() =>
      expect(
        asked.some((url) => url.pathname.endsWith(`${PLATFORM}/activation`)),
      ).toBe(true),
    )
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(screen.queryByRole("heading", { name: FIRST_RUN })).toBeNull()
  })

  it("holds its first-run band back until the setup guide's offer answers", async () => {
    const asked = await renderMemberHome({
      windowCost: 0,
      periodCost: 0,
      firstRun: { activation: "pending", models: ["openai:gpt-4o-mini"] },
    })

    await vi.waitFor(() =>
      expect(
        asked.some((url) => url.pathname.endsWith(`${PLATFORM}/activation`)),
      ).toBe(true),
    )
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(screen.queryByRole("heading", { name: FIRST_RUN })).toBeNull()
  })

  it.each([
    [
      "the member skipped the guide",
      {
        activation: workspaceActivation({
          experience_eligible: false,
          dismissed: true,
        }),
        models: ["openai:gpt-4o-mini"],
      },
    ],
    [
      "there is no model to call, so the guide holds back",
      { activation: workspaceActivation(), models: [] },
    ],
    [
      "another of the member's workspaces has served a request, so the guide holds back",
      {
        activation: workspaceActivation(),
        models: ["openai:gpt-4o-mini"],
        elsewhere: 3,
      },
    ],
  ])("shows its first-run band when %s", async (_case, firstRun) => {
    await renderMemberHome({ windowCost: 0, periodCost: 0, firstRun })

    expect(
      await screen.findByRole("heading", { name: FIRST_RUN }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        "You need an active API key to run an agent through Platform.",
      ),
    ).toBeInTheDocument()
  })

  const SKIPPED = {
    activation: workspaceActivation({
      experience_eligible: false,
      dismissed: true,
    }),
    models: ["openai:gpt-4o-mini"],
  }

  it("shows the band where no sessions are recorded and nothing has been requested", async () => {
    await renderMemberHome({
      windowCost: 0,
      periodCost: 0,
      recordsNoSessions: true,
      requests: 0,
      firstRun: SKIPPED,
    })

    expect(
      await screen.findByRole("heading", { name: FIRST_RUN }),
    ).toBeInTheDocument()
  })

  it("keeps the band away where no sessions are recorded but requests are", async () => {
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      recordsNoSessions: true,
      firstRun: SKIPPED,
    })

    expect(await screen.findAllByText("1 requests")).not.toHaveLength(0)
    expect(screen.queryByRole("heading", { name: FIRST_RUN })).toBeNull()
  })

  it("claims no first run when the keys could not be read", async () => {
    await renderMemberHome({
      windowCost: 0,
      periodCost: 0,
      keysStatus: 403,
      firstRun: SKIPPED,
    })

    // The session count answers after the keys, which the band also waits on.
    const sessions = (await screen.findByText("Your sessions")).parentElement
    expect(
      await within(sessions as HTMLElement).findByText("0"),
    ).toBeInTheDocument()
    expect(screen.queryByText(/active API key to run an agent/)).toBeNull()
    expect(screen.queryByText(/You can see what runs through/)).toBeNull()
  })
})

describe("MemberHome, by model", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("lists one model once and opens the sessions of every id it ran as", async () => {
    const user = userEvent.setup()
    const glm = {
      label: "GLM 5.3",
      model_group: "z-ai/glm-5.3",
      is_other: false,
    }
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      hasTraces: true,
      url: "/?by=models",
      byModel: [
        { ...glm, key: "zai-org/GLM-5.3", cost: 1.5, requests: 2, tokens: 600 },
        {
          ...glm,
          key: "accounts/fireworks/models/glm-5p3",
          cost: 0.5,
          requests: 1,
          tokens: 300,
        },
      ],
    })
    const table = await screen.findByRole("grid", {
      name: "Your spend by models",
    })
    await within(table).findByRole("rowheader", { name: "GLM 5.3" })
    const [row, ...rest] = within(table).getAllByRole("row").slice(1)
    expect(rest).toHaveLength(0)
    expect(within(row).getByRole("rowheader")).toHaveTextContent("GLM 5.3")

    await user.click(within(row).getByRole("rowheader"))
    const landed = await screen.findByTestId("location")
    const [path, query] = (landed.textContent ?? "").split("?")
    expect(path).toBe("/traces")
    expect(new URLSearchParams(query).getAll("model")).toEqual([
      "zai-org/GLM-5.3",
      "accounts/fireworks/models/glm-5p3",
    ])
  })
})

/** Where a row's press landed, with the search it carried. */

describe("MemberHome, the limit on the member", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("shows a limit set on them alone, with what is left of it", async () => {
    const asked = await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      own: [
        ownSpendCeiling({
          scope_id: "om-wei",
          budget_id: "b-wei",
          max_budget: 30,
          current_spend: 12.5,
        }),
      ],
    })
    expect(await screen.findByText("$17.50 left this week")).toBeVisible()
    expect(screen.getByText("Your limit")).toBeVisible()
    expect(screen.getByText(formatUsd(30))).toBeVisible()
    expect(screen.getByText("Set on you by an owner or admin.")).toBeVisible()
    // Their own limits, never the organization's list of everyone's.
    const paths = asked.map((url) => url.pathname)
    expect(paths.some((path) => path.endsWith("/spend-ceilings/mine"))).toBe(
      true,
    )
    expect(paths.some((path) => path.endsWith("/spend-ceilings"))).toBe(false)
  })

  it("says the workspace's limit for each person is everyone's", async () => {
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      own: [
        ownSpendCeiling({
          scope_type: "workspace_member",
          scope_id: "wm-wei",
          budget_id: "b-weekly",
          max_budget: 40,
          current_spend: 41,
        }),
      ],
    })
    expect(await screen.findByText("Used up this week")).toBeVisible()
    expect(
      screen.getByText("The limit for each person added to Platform."),
    ).toBeVisible()
  })

  it("shows a cap on requests alone, not none", async () => {
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      own: [
        ownSpendCeiling({
          scope_id: "om-wei",
          max_budget: null,
          request_limit: 100,
          current_requests: 60,
        }),
      ],
    })
    expect(await screen.findByText("40 left this week")).toBeVisible()
    expect(screen.getByText("100 requests")).toBeVisible()
    expect(screen.queryByText("None set on you")).toBeNull()
  })

  it("says a dollar limit is used up once its request cap is", async () => {
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      own: [
        ownSpendCeiling({
          scope_id: "om-wei",
          max_budget: 30,
          current_spend: 5,
          request_limit: 10,
          current_requests: 10,
        }),
      ],
    })
    expect(await screen.findByText("Used up this week")).toBeVisible()
    expect(screen.getByText(formatUsd(30))).toBeVisible()
    expect(screen.queryByText(/left this week/)).toBeNull()
  })

  it("says none is set on them when none is", async () => {
    await renderMemberHome({ windowCost: 2, periodCost: 2, own: [] })
    expect(await screen.findByText("None set on you")).toBeVisible()
    expect(screen.getByText("None")).toBeVisible()
    expect(screen.queryByText("Not shown")).toBeNull()
  })

  it("says the limit could not be loaded, not none, without the caller's roster row", async () => {
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      member: organizationMember({ organization_member_id: "om-someone" }),
      own: [],
    })
    await vi.waitFor(() =>
      expect(screen.getAllByText("Could not load").length).toBe(1),
    )
    expect(screen.queryByText("None set on you")).toBeNull()
  })

  it("says the limit could not be loaded when its read fails", async () => {
    await renderMemberHome({ windowCost: 2, periodCost: 2, own: "error" })
    await vi.waitFor(
      () => expect(screen.getAllByText("Could not load").length).toBe(1),
      { timeout: 4000 },
    )
    expect(screen.queryByText("None set on you")).toBeNull()
  })
})

describe("MemberHome, sessions", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  async function spendTable() {
    const table = await screen.findByRole("grid", {
      name: "Your spend by api keys",
    })
    await within(table).findByText("laptop")
    return table
  }

  it("offers no session figure or link where the deployment records none", async () => {
    const user = userEvent.setup()
    await renderMemberHome({ windowCost: 2, periodCost: 2 })
    const table = await spendTable()
    expect(screen.queryByText("Your sessions")).toBeNull()
    expect(screen.queryByText(/A row opens its sessions/)).toBeNull()
    expect(await findRowMenuItem(user, /See its sessions/, table)).toBeNull()
    // The strip keeps four figures: the owner's Failures takes the place.
    expect(screen.getByText("Failures")).toBeVisible()
  })

  it("counts and links the member's sessions where the deployment records them", async () => {
    const user = userEvent.setup()
    await renderMemberHome({ windowCost: 2, periodCost: 2, hasTraces: true })
    const table = await spendTable()
    expect(screen.getByText("Your sessions")).toBeVisible()
    expect(
      await screen.findByRole("link", { name: "See your sessions" }),
    ).toBeVisible()
    expect(screen.getByText(/A row opens its sessions/)).toBeVisible()
    expect(
      await findRowMenuItem(user, /See its sessions/, table),
    ).not.toBeNull()
    expect(screen.queryByText("Failures")).toBeNull()
  })
})

describe("MemberHome, who paid", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("keeps the request count on Tokens once the split and the cache share both take a subline", async () => {
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      hosted: 0.5,
      cached: 250,
    })
    expect(
      await screen.findByText(
        `${formatUsd(0.5)} hosted · ${formatUsd(1.5)} own keys`,
      ),
    ).toBeVisible()
    expect(
      screen.getByText(/^1 requests? · 25\.0% of input from cache$/),
    ).toBeVisible()
  })
})

describe("MemberHome, by provider", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  async function providerTable() {
    const table = await screen.findByRole("grid", {
      name: "Your spend by providers",
    })
    await within(table).findByText("Anthropic")
    return table
  }

  it("remembers the window picked, the default included", async () => {
    const user = userEvent.setup()
    localStorage.clear()
    await renderMemberHome({ windowCost: 2, periodCost: 2 })
    const picker = await screen.findByRole("radiogroup", { name: "Window" })

    await user.click(within(picker).getByRole("radio", { name: "7D" }))
    expect(localStorage.getItem("otari.home.period")).toBe("7d")

    await user.click(within(picker).getByRole("radio", { name: "30D" }))
    expect(localStorage.getItem("otari.home.period")).toBe("30d")
  })

  it("offers Providers beside their keys and models", async () => {
    await renderMemberHome({ windowCost: 2, periodCost: 2 })
    const cuts = await screen.findByRole("radiogroup", {
      name: "Break down by",
    })
    expect(
      within(cuts)
        .getAllByRole("radio")
        .map((radio) => radio.closest("label")?.textContent),
    ).toEqual(["API keys", "Models", "Providers"])
  })

  it("lists their spend by provider, the unrecorded ones as one row", async () => {
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      url: "/?by=providers",
    })
    const table = await providerTable()
    const anthropic = within(table).getByRole("row", { name: /Anthropic/ })
    expect(within(anthropic).getByText("75%")).toBeVisible()
    expect(
      await within(anthropic).findByText("claude-sonnet-5"),
    ).toBeInTheDocument()
    const unknown = within(table).getByRole("row", {
      name: /Unknown provider/,
    })
    expect(within(unknown).getByText("25%")).toBeVisible()
    expect(screen.getByText(/A row opens its requests/)).toBeVisible()
  })

  it("opens their own requests to that provider", async () => {
    const user = userEvent.setup()
    await renderMemberHome({
      windowCost: 2,
      periodCost: 2,
      url: "/?by=providers",
    })
    const table = await providerTable()
    await user.click(within(table).getByText("Anthropic"))
    const landed = await screen.findByTestId("location")
    const [path, query] = (landed.textContent ?? "").split("?")
    expect(path).toBe("/requests")
    const search = new URLSearchParams(query)
    expect(search.get("provider")).toBe("anthropic")
    expect(search.get("user_id")).toBe("user-wei")
    expect(search.get("start_date")).toBeTruthy()
  })
})

describe("MemberHome, the window", () => {
  afterEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it("ends every read of yesterday at midnight, sessions included", async () => {
    const asked = await renderMemberHome({
      windowCost: 41,
      periodCost: 41,
      hasTraces: true,
      url: "/?period=yesterday",
    })
    expect(await screen.findByText("Spent yesterday")).toBeVisible()
    expect(screen.getByText("yesterday in Platform")).toBeVisible()
    const reads = asked.filter(
      (url) =>
        url.searchParams.has("start_date") || url.searchParams.has("start"),
    )
    // The window, the one before it and the session count.
    expect(reads.length).toBeGreaterThanOrEqual(3)
    for (const url of reads) {
      expect(
        url.searchParams.get("end_date") ?? url.searchParams.get("end"),
        String(url),
      ).toBeTruthy()
    }
  })

  it("labels its figures over three months, not over a count of days", async () => {
    await renderMemberHome({ windowCost: 2, periodCost: 2, url: "/?period=3m" })
    expect(await screen.findByText("Spent, 3 months")).toBeVisible()
    expect(screen.getByText("Tokens, 3 months")).toBeVisible()
  })
})
