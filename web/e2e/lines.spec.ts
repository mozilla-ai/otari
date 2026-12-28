import { readdirSync } from "node:fs"

import { expect, type Page, type Route, test } from "@playwright/test"

import { API_ROOT } from "@/shared/api/client"
import { receipt, receiptDetail } from "@/tests/fixtures"
import { testActivity } from "@/tests/traceActivity"

import { authHeaders, gotoRoute, login, openNewActivity } from "./helpers"
import { describeProblems, LINES, lineProblems } from "./lines"
import { LOOK, picturePath } from "./look"

// A phone, a tablet, a laptop, and a window wider than the content's measure.
const WIDTHS = [390, 820, 1440, 2200]

// `LOOK=/people pnpm run e2e:look` keeps that one page and saves what it
// measured as pictures, in both themes (web/design/check.md).

// Read off the route files, so a page added tomorrow is measured without being
// listed here. One with a parameter needs a sample below.
const ROUTES = readdirSync(new URL("../src/routes", import.meta.url), {
  recursive: true,
})
  .map(String)
  .filter((file) => file.endsWith(".tsx") && !file.startsWith("__"))
  // A directory is a dot in the flat spelling of the same address.
  .map((file) => file.replace(/\.tsx$/, "").replaceAll(/[\\/]/g, "."))
  // A layout route is measured through its children.
  .filter(
    (name, _, all) =>
      name !== "$" && !all.some((other) => other.startsWith(`${name}.`)),
  )
  .map(
    (name) =>
      `/${name
        .split(".")
        .filter((part) => !part.startsWith("_") && part !== "index")
        .map((part) => part.replace(/_$/, ""))
        .join("/")}`,
  )

if (LOOK && !ROUTES.includes(LOOK))
  throw new Error(`No page at ${LOOK}. Use one of:\n${ROUTES.join("\n")}`)

/**
 * What an API that is not built yet will answer, by its path under the API
 * root: `"/webhooks": [{ id: "wh_1", url: "https://example.com" }]`.
 */
const MOCKED: Record<string, unknown> = {}

function mockedBody(route: Route) {
  return MOCKED[new URL(route.request().url()).pathname.slice(API_ROOT.length)]
}

async function answerMocked(page: Page) {
  if (Object.keys(MOCKED).length === 0) return
  await page.route(`**${API_ROOT}/**`, (route) => {
    const body = mockedBody(route)
    return body === undefined
      ? route.fallback()
      : route.fulfill({ json: body as object })
  })
}

const SAMPLES: Record<string, string | ((page: Page) => Promise<string>)> = {
  "/admin/hosted-providers/$name": `/admin/hosted-providers/${LINES.hostedProvider}`,
  "/routing/$name": `/routing/${LINES.policy}`,
  "/models/$": "/models/openai/gpt-parity-priced",
  "/guardrails/$id": async (page) => `/guardrails/${await spendRule(page)}`,
  "/rules/$ruleId": async (page) => `/rules/${await spendRule(page)}`,
  "/people/$personId": async (page) =>
    `/people/${await firstId(page, "/organizations/me/members?skip=0&limit=1", "organization_member_id")}`,
  "/workspaces/$workspaceId": async (page) =>
    `/workspaces/${await firstId(page, "/workspaces?skip=0&limit=1", "id")}`,
  "/mcp-servers/$serverId": (page) => mcpServer(page, "/mcp-servers"),
  "/tools/mcp-servers/$serverId": (page) =>
    mcpServer(page, "/tools/mcp-servers"),
  "/organization/mcp-servers/$serverId": async (page) =>
    `/organization/mcp-servers/${await firstId(page, "/organizations/me/mcp-servers", "id")}`,
}

async function read(page: Page, path: string) {
  const response = await page.request.get(`${API_ROOT}${path}`, {
    headers: authHeaders,
  })
  const body = await response.json()
  return (Array.isArray(body) ? body : (body.data ?? body.items)) as Record<
    string,
    string
  >[]
}

async function firstId(page: Page, path: string, key: string) {
  const [row] = await read(page, path)
  expect(row, `${path} is empty, so there is no page to open`).toBeTruthy()
  return row[key]
}

async function spendRule(page: Page) {
  return `spend-${await firstId(page, "/organizations/me/spend-ceilings", "id")}`
}

async function mcpServer(page: Page, base: string) {
  const workspace = await firstId(page, "/workspaces?skip=0&limit=1", "id")
  return `${base}/${await firstId(page, `/workspaces/${workspace}/mcp-servers`, "id")}`
}

/** What the page's lists hold while it is measured. */
const STATES = {
  "with rows": async () => {},
  // The record the address names stays, or its page is only "not found".
  empty: async (page: Page, address: string) => {
    const named = address
      .split("/")
      .at(-1)
      ?.replace(/^spend-/, "")
    const kept = (rows: unknown[]) =>
      rows.filter((row) =>
        ["id", "name", "organization_member_id"].some(
          (key) => (row as Record<string, unknown> | null)?.[key] === named,
        ),
      )
    await eachList(page, async (route) => {
      const mocked = mockedBody(route)
      if (Array.isArray(mocked)) return route.fulfill({ json: kept(mocked) })
      const response = await route.fetch()
      const body = await response.json().catch(() => null)
      if (Array.isArray(body))
        return route.fulfill({ response, json: kept(body) })
      if (!body || typeof body !== "object") return route.fulfill({ response })
      const emptied = Object.fromEntries(
        Object.entries(body).map(([key, value]) => {
          if (Array.isArray(value)) return [key, kept(value)]
          return [key, /^(count|total)$/.test(key) ? 0 : value]
        }),
      )
      return route.fulfill({ response, json: emptied })
    })
  },
  loading: async (page: Page) => {
    await eachList(page, () => new Promise(() => {}))
  },
} satisfies Record<string, (page: Page, address: string) => Promise<void>>

/** Every read but the ones that decide who is signed in and what they may see. */
async function eachList(page: Page, answer: (route: Route) => Promise<void>) {
  await page.route(`**${API_ROOT}/**`, (route) => {
    const url = new URL(route.request().url())
    const isShell =
      /\/(auth|bootstrap|health|settings|me|workspaces|activation)\b[^/]*$/.test(
        url.pathname,
      ) || /\/auth\//.test(url.pathname)
    return route.request().method() !== "GET" || isShell
      ? route.fallback()
      : answer(route)
  })
}

async function settle(page: Page, state: keyof typeof STATES) {
  await expect(page.locator("main")).toBeVisible()
  if (state === "loading") {
    await page.waitForTimeout(700)
    await expectRealPage(page)
    return
  }
  await page.waitForLoadState("networkidle", { timeout: 5000 }).catch(() => {})
  await expect(
    page.locator("main :is([data-loading], .animate-pulse, .spinner)"),
  ).toHaveCount(0)
  await expectRealPage(page)
  await painted(page)
}

/** A page that failed to load, or found nothing, has few lines to get wrong. */
async function expectRealPage(page: Page) {
  const main = page.locator("main")
  await expect(main.getByRole("alert")).toHaveCount(0)
  await expect(
    main.getByText(/^(.+ not found|No .+ at this link)$/),
  ).toHaveCount(0)
}

/**
 * Once nothing has moved for three frames. Under reduced motion everything has a
 * transition an instant long, the page's gutter included, so what a resize moves
 * lands a frame late, and what is sized by that another one.
 */
async function painted(page: Page) {
  await page.evaluate(
    () =>
      new Promise<void>((done) => {
        const places = () =>
          Array.from(document.querySelectorAll("body *"), (el) => {
            const { left, right, top } = el.getBoundingClientRect()
            return `${left} ${right} ${top}`
          }).join()
        let before = ""
        let still = 0
        // Something that never rests is measured as it is after a second.
        let left = 60
        const next = () => {
          const now = places()
          still = now === before ? still + 1 : 0
          before = now
          if (still === 3 || left-- === 0) done()
          else requestAnimationFrame(next)
        }
        requestAnimationFrame(next)
      }),
  )
}

/** Saves the page as it stands, a failed one included: that is worth seeing. */
async function look(page: Page, name: string) {
  // `main` scrolls inside the shell, so the window grows to show all of it. Not
  // under a dialog, which would then float in the middle of a tall page.
  const viewport = page.viewportSize()
  const hidden = await page.evaluate(() => {
    const main = document.querySelector("main")
    return !main || document.querySelector("[role=dialog]")
      ? 0
      : main.scrollHeight - main.clientHeight
  })
  if (viewport && hidden > 0)
    await page.setViewportSize({
      ...viewport,
      height: viewport.height + hidden,
    })
  for (const colorScheme of ["dark", "light"] as const) {
    await page.emulateMedia({ colorScheme })
    await painted(page)
    await page.screenshot({
      path: picturePath(`${name}-${colorScheme}`),
      animations: "disabled",
    })
  }
  if (viewport && hidden > 0) {
    await page.setViewportSize(viewport)
    await painted(page)
  }
}

/** Measures what is on screen at every width. */
async function expectLines(
  page: Page,
  state: keyof typeof STATES,
  name: string = state,
) {
  const found: string[] = []
  for (const width of WIDTHS) {
    await page.setViewportSize({ width, height: 1000 })
    await settle(page, state).finally(
      () => LOOK && look(page, `${name}-${width}`),
    )
    const problems = await lineProblems(page)
    if (problems.length)
      found.push(`${width}px wide:\n${describeProblems(problems)}`)
  }
  expect(found.join("\n"), "lines break the rules in web/design/lines.md").toBe(
    "",
  )
}

test("every route with a parameter has a sample", () => {
  const missing = ROUTES.filter(
    (route) => route.includes("$") && !(route in SAMPLES),
  )
  expect(missing, "add a sample to SAMPLES in e2e/lines.spec.ts").toEqual([])
})

for (const [state, prepare] of Object.entries(STATES)) {
  test.describe(`lines on a page ${state}`, () => {
    // The page keeps polling, and a handler still fetching when its test ends
    // fails the run outside any test. A loading page's handlers never finish.
    if (state !== "loading")
      test.afterEach(({ page }) => page.unrouteAll({ behavior: "wait" }))

    for (const route of ROUTES.filter((one) => !LOOK || one === LOOK)) {
      test(`${route} ${state}`, async ({ page }) => {
        await login(page)
        const sample = SAMPLES[route] ?? route
        const address = typeof sample === "string" ? sample : await sample(page)
        await answerMocked(page)
        await prepare(page, address)
        await gotoRoute(page, address)
        await expectLines(page, state as keyof typeof STATES)
      })
    }
  })
}

/** What opens over a page has walls of its own. */
const OPENED: [
  name: string,
  route: string,
  open: (page: Page) => Promise<void>,
][] = [
  [
    "a request's panel",
    "/requests",
    (page) => page.getByRole("row").nth(1).click(),
  ],
  [
    "a session's panel",
    "/traces",
    (page) => page.getByRole("row").nth(1).click(),
  ],
  [
    "a form dialog",
    "/budgets",
    (page) => page.getByRole("button", { name: "Add budget" }).click(),
  ],
  [
    "a list in a dialog",
    "/people",
    (page) => page.getByRole("button", { name: "Add people" }).click(),
  ],
]

for (const address of [
  "/models",
  // Signed out, only a hosted provider's models have a page.
  "/models/deepseek/deepseek-v3.2",
  "/providers",
  `/providers/${LINES.hostedProvider}`,
]) {
  test(`${address} signed out`, async ({ page }) => {
    await page.goto(address)
    await expect(page.getByRole("banner")).toContainText("Providers")
    await expectLines(page, "with rows")
  })
}

/**
 * Forty sessions over two days: more than the list opens with. Closer together
 * as a month begins, for all of them to be of it.
 */
const busy = () => {
  const now = Date.now()
  const today = new Date(now)
  const month = new Date(today.getFullYear(), today.getMonth()).getTime()
  const minute = Math.min(60_000, (now - month) / (41 * 70))
  return testActivity({
    start: now - 30 * 86_400_000,
    sessions: Array.from({ length: 40 }, (_, n) => ({
      id: `s${n}`,
      name: "Move the sign-in form onto the shared field",
      harness: ["claude-code", "codex", null][n % 3],
      calls: [0, 1, 2].map((step) => ({
        at: now - ((n + 1) * 70 - step) * minute,
        model: ["claude-opus-4-8", "gpt-5.4"][n % 2],
        task: n % 4 ? `acme/web@${n % 2 ? "main" : "sign-in-form"}` : undefined,
        cost: 0.2 + (n % 5) / 4,
        failed: n % 9 === 4 && step === 1,
      })),
    })),
  })
}

for (const [name, address] of [
  ["the month", "/"],
  ["a week of one model", "/?show=7d&model=gpt-5.4"],
]) {
  test(`lines around ${name} of a developer's own activity`, async ({
    page,
  }) => {
    const activity = busy()
    await login(page)
    await page.route(`**${API_ROOT}/**/traces/activity?**`, (route) =>
      route.fulfill({ json: activity }),
    )
    await gotoRoute(page, address)
    await openNewActivity(page)
    await expect(page.getByRole("region", { name: "Sessions" })).toBeVisible()
    await expectLines(page, "with rows")
  })
}

test("lines where a developer's own activity has nothing in the week", async ({
  page,
}) => {
  const now = Date.now()
  const activity = testActivity({
    start: now - 30 * 86_400_000,
    sessions: [{ id: "a", calls: [{ at: now - 10 * 86_400_000 }] }],
  })
  await login(page)
  await page.route(`**${API_ROOT}/**/traces/activity?**`, (route) =>
    route.fulfill({ json: activity }),
  )
  await gotoRoute(page, "/?show=7d")
  await openNewActivity(page)
  await expect(page.getByText("Nothing ran in this view.")).toBeVisible()
  await expectLines(page, "with rows")
})

test("lines while a developer's own activity loads", async ({ page }) => {
  await login(page)
  await page.route(`**${API_ROOT}/**/traces/activity?**`, () => {})
  await gotoRoute(page, "/")
  await openNewActivity(page)
  await expect(page.getByText("Loading your calls")).toBeAttached()
  await expectLines(page, "loading")
})

test("lines in a task's detail", async ({ page }) => {
  test.skip(!!LOOK && LOOK !== "/", "another page is being looked at")
  await login(page)
  await page.route(`**${API_ROOT}/organizations/me/receipts**`, (route) =>
    route.fulfill({
      json: route.request().url().includes("/detail")
        ? receiptDetail()
        : { start: "", end: "", items: [receipt()], has_more: false },
    }),
  )
  await gotoRoute(page, "/?by=tasks")
  await page.getByRole("grid", { name: "Spend by task" }).waitFor()
  await page.getByRole("row").nth(1).click()
  await expect(page.getByRole("region", { name: "By model" })).toBeVisible()
  await expectLines(page, "with rows", "a task")
})

for (const [name, route, open] of OPENED.filter(
  ([, route]) => !LOOK || route === LOOK,
)) {
  test(`lines in ${name}`, async ({ page }) => {
    await login(page)
    await answerMocked(page)
    await page.setViewportSize({ width: 1440, height: 1000 })
    await gotoRoute(page, route)
    await settle(page, "with rows")
    await open(page)
    await expect(
      page.locator("[data-side-panel], [role=dialog]").first(),
    ).toBeVisible()
    await expectLines(page, "with rows", name)
  })
}
