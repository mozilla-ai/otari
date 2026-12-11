import { expect, type Page } from "@playwright/test"

import { API_ROOT } from "@/shared/api/client"

import {
  authHeaders,
  expectOk,
  gotoRoute,
  login,
  pressRowAction,
} from "../helpers"
import { captureScreenshot, test } from "./fixtures"

/**
 * Give the deployment's own organization a BYO provider key to draw.
 *
 * Nothing else in the suite makes one, and the two entries below are about the
 * page that lists them, so without this they capture an empty table. Idempotent:
 * a warm database already has the key and answers 409.
 *
 * The credential is deliberately not a working one. Creating a key dials the
 * provider for its model list and tolerates a dial that fails, so the key lands
 * either way, and the row's Models control, which is what these entries press,
 * is drawn from the key rather than from what the dial returned.
 */
async function ensureOrgProviderKey(page: Page): Promise<void> {
  const created = await page.request.post(
    `${API_ROOT}/organizations/me/provider-keys`,
    {
      headers: authHeaders,
      data: {
        provider: "openai",
        name: "Screenshot key",
        api_key: "sk-not-a-real-credential",
      },
    },
  )
  if (created.status() !== 409) {
    await expectOk(created, "create organization provider key")
  }
}

// The models the hosted provider's page draws: three vendors, so the vendor
// rows show, and one model with no price, so the unpriced badge does too.
const HOSTED_MODELS: ReadonlyArray<{ model: string; price?: number }> = [
  { model: "Qwen/Qwen3.5-9B", price: 0.1 },
  { model: "Qwen/Qwen3-Coder-480B", price: 2 },
  { model: "deepseek-ai/DeepSeek-V3.2", price: 0.6 },
  { model: "black-forest-labs/FLUX.1-schnell" },
]

// A hosted provider for its page to draw. Pointed at the discard port, so the
// create's model listing fails at once and its models are added by hand.
async function ensureHostedProvider(page: Page): Promise<void> {
  const created = await page.request.post(`${API_ROOT}/hosted-providers`, {
    headers: authHeaders,
    data: {
      provider: "openai",
      name: "screenshot-hosted",
      api_key: "sk-not-a-real-credential",
      api_base: "http://127.0.0.1:9/v1",
    },
  })
  if (created.status() === 409) return
  await expectOk(created, "create hosted provider")
  for (const { model, price } of HOSTED_MODELS) {
    const added = await page.request.post(
      `${API_ROOT}/hosted-providers/screenshot-hosted/models`,
      {
        headers: authHeaders,
        data:
          price === undefined
            ? { model }
            : {
                model,
                input_price_per_million: price,
                output_price_per_million: price,
              },
      },
    )
    await expectOk(added, `offer ${model}`)
  }
}

// One entry per destination the nav registry can reach. The matrix in
// playwright.config.ts multiplies each of these by three viewports and both
// themes, so adding a page here is the whole cost of covering it.
//
// Routes are opened directly rather than clicked to, because this suite is
// about how a page renders, not how it is reached: the parity specs own
// navigation. The router is on hash history, so `gotoRoute` builds "/#<route>".
const WORKSPACE_ROUTES: ReadonlyArray<{
  readonly route: string
  readonly name: string
  readonly heading: RegExp
  /** Creates what the page draws, where the seed holds none of it. */
  readonly prepare?: (page: Page) => Promise<void>
}> = [
  { route: "/", name: "overview", heading: /activity/i },
  // The one page in this matrix with no page title, which is why its heading
  // regex names the greeting instead: a chat surface heads with the composer
  // and its own empty state, not with a title band, and the seeded deployment
  // serves a mock provider so that state is what renders.
  {
    route: "/playground",
    name: "playground",
    heading: /what can i help with/i,
  },
  { route: "/models", name: "models", heading: /models/i },
  {
    route: "/models/openai/gpt-parity-priced",
    name: "model-detail",
    // The page's own title, so a 404 does not pass for a model.
    heading: /parity/i,
  },
  { route: "/guardrails", name: "guardrails", heading: /guardrails/i },
  { route: "/routing", name: "routing", heading: /routing/i },
  { route: "/keys", name: "keys", heading: /keys/i },
  // The selected workspace's roster, which is not the organization one below:
  // this page is on the workspace rail and stops at the workspace it names.
  { route: "/members", name: "members", heading: /members/i },
  { route: "/budgets", name: "budgets", heading: /spend & budgets/i },
  // The member roster now carries what the users page used to: model access,
  // blocking, and per-person spend. It is on the organization rail, which this
  // matrix reaches by URL like every other route here.
  {
    route: "/organization/members",
    name: "organization-members",
    heading: /members/i,
  },
  // The other way somebody becomes a member. Its own entry rather than folded
  // into the roster's: the claim table and the record-to-publish card are what
  // this page is, and neither appears anywhere else. Captured here only, and not
  // also by a test in the organization-rail block below: that block's tests do
  // exactly what `open` does, so a second one would be a duplicate baseline to
  // keep in step for no extra coverage.
  {
    route: "/organization/domains",
    name: "organization-domains",
    heading: /email domains/i,
  },
  // Traces' three views, one baseline each: they share the heading and the tab
  // row, and differ below it.
  { route: "/requests", name: "requests", heading: /traces/i },
  { route: "/traces", name: "sessions", heading: /traces/i },
  {
    route: "/router-savings",
    name: "router-savings",
    heading: /routing/i,
  },
  { route: "/tools", name: "tools", heading: /tools/i },
  // A narrowed Tools child is no longer the page above with two services
  // hidden: it heads with the tool's own status row, and its group titles drop
  // the service prefix the combined page needs. One of the two is enough for
  // that difference, and web search is the one that also carries the search
  // tools drill-in.
  {
    route: "/tools/web-search",
    name: "tools-web-search",
    heading: /web search/i,
  },
  // A page in its own right rather than a filtered view, and nothing else
  // captures its table. Captured at rest, so its two dialogs are covered by
  // neither this nor the vitest suite.
  {
    route: "/mcp-servers",
    name: "tools-mcp-servers",
    heading: /mcp servers/i,
  },
  // The organization's own servers, on the organization rail. Captured at
  // rest, an empty table on a fresh gateway; a server's own page and its
  // Workspaces table need a stored server, which the seed does not hold.
  {
    route: "/organization/mcp-servers",
    name: "organization-mcp-servers",
    heading: /mcp servers/i,
  },
  // The deployment's own pages, reached from the account menu rather than
  // from a rail, and covered here all the same for the reason /account below
  // is: this matrix is about how a page renders, not about which control opens
  // it. Accounts is not the members roster above, which stops at this
  // organization's boundary.
  { route: "/settings", name: "settings", heading: /settings/i },
  {
    route: "/admin/accounts",
    name: "admin-accounts",
    heading: /accounts/i,
  },
  {
    route: "/admin/hosted-providers",
    name: "admin-hosted-providers",
    heading: /hosted providers/i,
  },
  {
    route: "/admin/hosted-providers/screenshot-hosted",
    name: "admin-hosted-provider-detail",
    // The provider's own title, so "No hosted provider named" does not pass.
    heading: /^screenshot-hosted$/i,
    prepare: ensureHostedProvider,
  },
  {
    route: "/admin/recommender",
    name: "admin-subagent-router",
    heading: /subagent router/i,
  },
  {
    route: "/admin/budgets",
    name: "admin-budgets",
    heading: /deployment budgets/i,
  },
  {
    route: "/admin/web-search",
    name: "admin-web-search",
    heading: /^web search$/i,
  },
  {
    route: "/admin/code-execution",
    name: "admin-code-execution-pricing",
    heading: /code execution pricing/i,
  },
  // Reached from the account menu rather than the rail, and covered here all
  // the same: what this matrix is for is how a page renders on a phone and in
  // the dark, which does not depend on which control opens it.
  { route: "/account", name: "account", heading: /account settings/i },
  // Also reached from chrome rather than a rail (the scope switcher, and only
  // while something is waiting). Captured in its empty state, which is the one
  // a seeded deployment has: the operator identity holds no invitation, and
  // there is no second organization to send it one.
  { route: "/invitations", name: "invitations", heading: /invitations/i },
]

async function open(page: Page, route: string, heading: RegExp): Promise<void> {
  await gotoRoute(page, route)
  await expect(
    page.getByRole("heading", { name: heading }).first(),
  ).toBeVisible()
}

// Deliberately not `mode: "serial"`, though the ordering it provides is already
// there: playwright.config.ts runs the whole suite with one worker, so these run
// in declaration order regardless. What serial would add is the part this suite
// cannot afford, that a failing test skips every test after it in the file. One
// page whose look changed would then take every page below it out of the run,
// and a review would see one diff where there are five.
test.describe("workspace rail", () => {
  for (const { route, name, heading, prepare } of WORKSPACE_ROUTES) {
    test(name, async ({ page }) => {
      await login(page)
      await prepare?.(page)
      await open(page, route, heading)
      await captureScreenshot(page, name)
    })
  }
})

test.describe("organization rail", () => {
  test("organization general", async ({ page }) => {
    await login(page)
    // Reached by URL like everything else in this file, not through the
    // account menu: on the mobile viewport that menu lives inside the closed
    // drawer, so clicking it times out and the page is never captured at the
    // size most worth looking at.
    await gotoRoute(page, "/organization")
    await expect(
      page.getByRole("heading", { name: /organization/i }).first(),
    ).toBeVisible()
    await captureScreenshot(page, "organization-general")
  })

  test("organization members", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/organization/members")
    await expect(
      page.getByRole("heading", { name: /members/i }).first(),
    ).toBeVisible()
    await captureScreenshot(page, "organization-members")
  })

  test("workspaces", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/workspaces")
    await expect(
      page.getByRole("heading", { name: /workspaces/i }).first(),
    ).toBeVisible()
    await captureScreenshot(page, "workspaces")
  })

  test("workspace providers", async ({ page }) => {
    // A workspace's own page on its Providers tab, reached from the list the
    // way an admin reaches it, so the capture needs no workspace id up front.
    await login(page)
    await gotoRoute(page, "/workspaces")
    // Scoped to the page body: the rail's own links name workspaces too.
    await page
      .getByRole("main")
      .getByRole("link")
      .filter({ hasText: /workspace/i })
      .first()
      .click()
    await page.getByRole("button", { name: "Providers" }).click()
    await expect(page.getByRole("region", { name: "Providers" })).toBeVisible()
    await captureScreenshot(page, "workspace-providers")
  })

  test("organization providers", async ({ page }) => {
    // An organization's rate is set on the model row under the provider that
    // serves it, so this page is where pricing is captured.
    await login(page)
    await ensureOrgProviderKey(page)
    await gotoRoute(page, "/organization/provider-keys")
    await expect(
      page.getByRole("heading", { name: /^inference providers$/i }).first(),
    ).toBeVisible()
    await captureScreenshot(page, "organization-providers")
  })

  test("organization web search providers", async ({ page }) => {
    // One search key, set as the workspace default, so the capture shows the
    // table, its mark and the line under it; the fetch table stays empty. The
    // key is removed afterwards, so the workspace pages every project captures
    // show no organization key.
    await login(page)
    const keys = `${API_ROOT}/organizations/me/web-search-keys`
    const created = await page.request.post(keys, {
      headers: authHeaders,
      data: {
        kind: "search",
        provider: "exa",
        name: "Screenshot key",
        api_key: "exa-not-a-real-credential",
      },
    })
    await expectOk(created, "create organization web search key")
    const { id } = (await created.json()) as { id: string }
    try {
      await expectOk(
        await page.request.post(`${keys}/${id}/default`, {
          headers: authHeaders,
        }),
        "set the organization web search key as workspace default",
      )
      await gotoRoute(page, "/organization/web-search-keys")
      await expect(
        page.getByRole("heading", { name: /^web search providers$/i }).first(),
      ).toBeVisible()
      await captureScreenshot(page, "organization-web-search-providers")
    } finally {
      // Archiving also unsets the default, and only an archived key deletes.
      await page.request.post(`${keys}/${id}/archive`, { headers: authHeaders })
      await page.request.delete(`${keys}/${id}`, { headers: authHeaders })
    }
  })

  test("organization provider models panel", async ({ page }) => {
    // The panel is the point of the merge and opens below the table, so the
    // page capture above does not reach it. Expanded by pressing the row's own
    // control rather than by a seeded id, which is created at run time.
    await login(page)
    await ensureOrgProviderKey(page)
    await gotoRoute(page, "/organization/provider-keys")
    await pressRowAction(page.getByRole("main"), /^Models on /)
    await expect(
      page.getByRole("heading", { name: /^Models on / }),
    ).toBeVisible()
    await captureScreenshot(page, "organization-provider-models")
  })

  test("organization guardrails", async ({ page }) => {
    // Both tables empty on a fresh gateway, which is the first view an admin
    // gets and the one whose empty states have to read right.
    await login(page)
    await gotoRoute(page, "/organization/guardrails")
    await expect(
      page.getByRole("heading", { name: /^guardrails$/i }).first(),
    ).toBeVisible()
    await captureScreenshot(page, "organization-guardrails")
  })

  test("organization import", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/import")
    await expect(
      page.getByRole("button", { name: "Import from OpenRouter" }),
    ).toBeVisible()
    await captureScreenshot(page, "organization-import")
  })

  test("organization import from OpenRouter", async ({ page }) => {
    // The Connect step, the only one reachable without an OpenRouter account.
    await login(page)
    await gotoRoute(page, "/import?source=openrouter")
    await expect(
      page.getByRole("dialog", { name: "Import from OpenRouter" }),
    ).toBeVisible()
    await captureScreenshot(page, "organization-import-openrouter")
  })
})

/**
 * The organization-admin view of Spend & budgets.
 *
 * `/budgets` above captures the same page for the bootstrap operator, because
 * `login` exchanges the master key, and against whatever that organization
 * happens to hold. This one is the view the frontend standards owe a
 * screenshot for: an admin who does not operate the deployment, with both
 * sections populated.
 *
 * A seeded admin identity with a password would be the faithful way in, and this
 * harness has no password login: `login` is the only auth path and it is
 * master-key only. So the caller's own context read is stubbed instead, which is
 * the technique `public.spec.ts` already uses for the invitation pages. The two
 * organization-scoped reads are stubbed with it, because a master-key session is
 * still what the gateway sees and it would answer them for the operator's
 * organization rather than the shape this page is being captured for.
 *
 * What this does and does not cover: the layout, both themes and all three
 * viewports, which is what the matrix is for. It is not a claim that the role
 * gate works, which the vitest suite and the route tests own.
 */
async function stubAdminSpendView(page: Page): Promise<void> {
  await page.route("**/v1/organizations/me", async (route) => {
    const response = await route.fetch()
    const context = await response.json()
    await route.fulfill({
      json: { ...context, role: "admin", deployment_operator: false },
    })
  })
  await page.route("**/v1/organizations/me/budgets*", async (route) => {
    await route.fulfill({
      json: {
        data: [
          {
            budget_id: "11111111-1111-1111-1111-111111111111",
            organization_id: "22222222-2222-2222-2222-222222222222",
            name: "Engineering monthly",
            max_budget: 2500,
            budget_duration_sec: null,
            reset_alignment: "calendar_month",
            ceiling_count: 2,
            created_at: "2026-08-01T00:00:00+00:00",
            updated_at: "2026-08-01T00:00:00+00:00",
          },
          {
            budget_id: "33333333-3333-3333-3333-333333333333",
            organization_id: "22222222-2222-2222-2222-222222222222",
            name: "Trials, daily",
            max_budget: 25,
            budget_duration_sec: null,
            reset_alignment: "calendar_day",
            ceiling_count: 0,
            created_at: "2026-08-02T00:00:00+00:00",
            updated_at: "2026-08-02T00:00:00+00:00",
          },
        ],
        count: 2,
      },
    })
  })
  await page.route("**/v1/organizations/me/spend-ceilings*", async (route) => {
    await route.fulfill({
      json: {
        data: [
          {
            id: "44444444-4444-4444-4444-444444444444",
            scope_type: "organization",
            scope_id: "22222222-2222-2222-2222-222222222222",
            provider_key_id: null,
            budget_id: "11111111-1111-1111-1111-111111111111",
            name: "Whole organization",
            max_budget: 2500,
            current_spend: 412.5,
            reserved_spend: 3.25,
            budget_duration_sec: null,
            reset_alignment: "calendar_month",
            period_start: "2026-08-01T00:00:00+00:00",
            period_end: "2026-09-01T00:00:00+00:00",
            manageable: true,
            created_at: "2026-08-01T00:00:00+00:00",
            updated_at: "2026-08-01T00:00:00+00:00",
          },
          {
            // The row the otari-ai cutover writes: enforcing, and its figure set
            // outside this organization. Included so the marker is captured.
            id: "55555555-5555-5555-5555-555555555555",
            scope_type: "workspace",
            scope_id: "66666666-6666-6666-6666-666666666666",
            provider_key_id: "openai-eu",
            budget_id: "77777777-7777-7777-7777-777777777777",
            name: null,
            max_budget: 100,
            current_spend: 12,
            reserved_spend: 0,
            budget_duration_sec: 86400,
            reset_alignment: null,
            period_start: "2026-08-30T00:00:00+00:00",
            period_end: "2026-08-31T00:00:00+00:00",
            manageable: false,
            created_at: "2026-08-01T00:00:00+00:00",
            updated_at: "2026-08-01T00:00:00+00:00",
          },
        ],
        count: 2,
      },
    })
  })
}

/**
 * The member view of the workspace Members page.
 *
 * The organization's own roster is read-only there for a caller who does not
 * manage the organization (otari-ai#1960), because Members & roles is on the
 * organization rail and the shell opens that rail to nobody else. `login` is the
 * bootstrap operator, who is an owner, so the only way to capture the other
 * caller is to stub their context, as `stubAdminSpendView` does above and for
 * the same reason. The roster itself is served for real.
 */
test.describe("organization member", () => {
  test("workspace members", async ({ page }) => {
    await login(page)
    await page.route("**/v1/organizations/me", async (route) => {
      const response = await route.fetch()
      const context = await response.json()
      await route.fulfill({
        json: { ...context, role: "member", deployment_operator: false },
      })
    })
    await gotoRoute(page, "/members")
    await expect(
      page.getByRole("heading", { name: /^members$/i }).first(),
    ).toBeVisible()
    // Awaited past the loading rows, so the capture is the populated table.
    await expect(
      page.getByRole("heading", { name: "Organization members" }),
    ).toBeVisible()
    await captureScreenshot(page, "members-organization-roster")
  })
})

test.describe("organization admin", () => {
  test("organization spend and budgets", async ({ page }) => {
    await login(page)
    await stubAdminSpendView(page)
    await gotoRoute(page, "/budgets")
    await expect(
      page.getByRole("heading", { name: /spend & budgets/i }).first(),
    ).toBeVisible()
    // Awaited past the loading rows, so the capture is the populated tables
    // rather than two spinners.
    await expect(page.getByText("Engineering monthly")).toBeVisible()
    await expect(page.getByText("Set at the deployment level")).toBeVisible()
    await captureScreenshot(page, "organization-spend-budgets")
  })
})

test.describe("the keys page's one-time secret", () => {
  // The dialog at rest, which the matrix above cannot reach: its entries open a
  // route and capture it, and this is a state the page has to be put into.
  // Captured on every viewport and both themes like the rest, which is how the
  // phone gets covered: below 640px the dialog is a full-screen sheet, so the
  // mobile project is the only place that shape appears at all.
  test("the create dialog, on the form step", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/keys")
    await expect(
      page.getByRole("heading", { name: /keys/i }).first(),
    ).toBeVisible()
    // The heading's own action, not the empty state's: the seeded database has
    // rows, so there is no empty state, and this is the placement the whole
    // change is about.
    await page
      .getByRole("main")
      .getByRole("button", { name: "Create API key" })
      .first()
      .click()
    const dialog = page.getByRole("dialog")
    await expect(dialog).toBeVisible()
    await expect(dialog.getByLabel("Name")).toBeVisible()
    await captureScreenshot(page, "keys-create-dialog")
  })

  // The same dialog with its disclosure open, which is what makes the body
  // scroll: header and footer pinned, content moving between them.
  test("the create dialog, with More options open", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/keys")
    await expect(
      page.getByRole("heading", { name: /keys/i }).first(),
    ).toBeVisible()
    await page
      .getByRole("main")
      .getByRole("button", { name: "Create API key" })
      .first()
      .click()
    const dialog = page.getByRole("dialog")
    await dialog.getByRole("button", { name: "More options" }).click()
    await expect(dialog.getByText("Restrict this key’s models")).toBeVisible()
    await captureScreenshot(page, "keys-create-dialog-advanced")
  })
})

test.describe("the routing policy dialog", () => {
  // The first step: what the policy is for, one line per kind. The matrix at
  // the top of this file opens routes; this is a state the page has to be put
  // into, and on the mobile project it is also where the sheet appears.
  test("the create dialog, choosing a kind", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/routing")
    await expect(
      page.getByRole("heading", { name: /routing/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Create policy" }).first().click()
    const dialog = page.getByRole("dialog")
    await expect(dialog.getByRole("radio", { name: "Fallback" })).toBeVisible()
    await captureScreenshot(page, "routing-create-dialog-choice")
  })

  // The fallback form, with a backup row, which is the common case at its
  // tallest.
  test("the create dialog, on the fallback form", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/routing")
    await expect(
      page.getByRole("heading", { name: /routing/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Create policy" }).first().click()
    const dialog = page.getByRole("dialog")
    await dialog.getByRole("button", { name: "Continue" }).click()
    await expect(
      dialog.getByRole("combobox", { name: "Backup 1" }),
    ).toBeVisible()
    await captureScreenshot(page, "routing-create-dialog")
  })

  // A pool form: rows with a share, a mark and a remove each.
  test("the create dialog, on the split traffic form", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/routing")
    await expect(
      page.getByRole("heading", { name: /routing/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Create policy" }).first().click()
    const dialog = page.getByRole("dialog")
    // The input is visually hidden under its label, which takes the press.
    await dialog.getByText("Split traffic", { exact: true }).click()
    await expect(
      dialog.getByRole("radio", { name: "Split traffic" }),
    ).toBeChecked()
    await dialog.getByRole("button", { name: "Continue" }).click()
    await expect(
      dialog.getByRole("textbox", { name: /share/i }).first(),
    ).toBeVisible()
    await captureScreenshot(page, "routing-create-dialog-split")
  })
})

test.describe("a routing policy's page", () => {
  // A policy combining a split, a tier-down and a backup, so every editable
  // section has something in it. Written through the API and idempotent: the
  // write is an upsert by name.
  test("every section, filled in", async ({ page }) => {
    const written = await page.request.post(`${API_ROOT}/routing/policies`, {
      headers: authHeaders,
      data: {
        name: "screenshot-mixed",
        spec: {
          select: [
            {
              when: { budget_used_pct: { gte: 80 } },
              target: "openai:gpt-4o-mini",
            },
            {
              router: "weighted",
              candidates: [
                "openai:gpt-4o",
                "anthropic:claude-3-5-haiku-latest",
              ],
              weights: {
                "openai:gpt-4o": 70,
                "anthropic:claude-3-5-haiku-latest": 30,
              },
            },
            { default: "openai:gpt-4o" },
          ],
          on_failure: ["groq:llama-3.3-70b-versatile"],
        },
      },
    })
    await expectOk(written, "create routing policy")
    await login(page)
    await gotoRoute(page, "/routing/screenshot-mixed")
    await expect(
      page.getByRole("heading", { name: "screenshot-mixed" }),
    ).toBeVisible()
    await captureScreenshot(page, "routing-policy-page")
  })
})

test.describe("the budget dialog", () => {
  test("the create dialog", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/admin/budgets")
    await expect(
      page.getByRole("heading", { name: /deployment budgets/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Create budget" }).first().click()
    const dialog = page.getByRole("dialog")
    await expect(dialog.getByLabel("Name (optional)")).toBeVisible()
    await captureScreenshot(page, "budgets-create-dialog")
  })
})

test.describe("the workspace dialogs", () => {
  test("the create dialog, from the page", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/workspaces")
    await expect(
      page.getByRole("heading", { name: /workspaces/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Create workspace" }).first().click()
    const dialog = page.getByRole("dialog", { name: "New workspace" })
    await expect(dialog.getByLabel("Name")).toBeVisible()
    await captureScreenshot(page, "workspaces-create-dialog")
  })
})

test.describe("the hosted provider dialog", () => {
  test("the add dialog, empty", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/admin/hosted-providers")
    await expect(
      page.getByRole("heading", { name: /hosted providers/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Add provider" }).first().click()
    const dialog = page.getByRole("dialog", { name: "Add hosted provider" })
    await expect(
      dialog.getByRole("combobox", { name: "Provider" }),
    ).toBeVisible()
    await captureScreenshot(page, "hosted-providers-add-dialog")
  })

  test("the add dialog, on a custom endpoint", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/admin/hosted-providers")
    await expect(
      page.getByRole("heading", { name: /hosted providers/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Add provider" }).first().click()
    const dialog = page.getByRole("dialog", { name: "Add hosted provider" })
    await dialog.getByRole("combobox", { name: "Provider" }).fill("OpenAI")
    await page.getByRole("option", { name: "OpenAI", exact: true }).click()
    await dialog
      .getByRole("textbox", { name: "API base URL" })
      .fill("http://127.0.0.1:9/v1")
    await dialog.getByText("Serve models not on its list").click()
    await captureScreenshot(page, "hosted-providers-add-dialog-custom")
  })
})

test.describe("the domain dialog", () => {
  // The suite's only `sm` dialog, which is the width nothing else here covers.
  test("the claim dialog", async ({ page }) => {
    await login(page)
    await gotoRoute(page, "/organization/domains")
    await expect(
      page.getByRole("heading", { name: /email domains/i }).first(),
    ).toBeVisible()
    await page.getByRole("button", { name: "Claim domain" }).first().click()
    const dialog = page.getByRole("dialog", { name: "New domain" })
    await expect(dialog.getByLabel(/^Domain/)).toBeVisible()
    await captureScreenshot(page, "organization-domains-claim-dialog")
  })
})

test("OAuth app consent", async ({ page }) => {
  await login(page)
  // An external app's authorization redirect starts a fresh dashboard document.
  await page.goto("about:blank")
  await page.goto(
    "/oauth/authorize?client_id=thunderbolt&redirect_uri=http%3A%2F%2Flocalhost%3A5199%2Foauth%2Fotari",
  )
  await expect(
    page.getByRole("heading", { name: "Connect Thunderbolt" }),
  ).toBeVisible()
  await expect(page.getByRole("button", { name: "Allow access" })).toBeVisible()
  await captureScreenshot(page, "oauth-app-consent")
})
