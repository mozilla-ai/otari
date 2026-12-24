import { expect, type Page, type Request, test } from "@playwright/test"

import { API_ROOT } from "@/shared/api/client"
import { login, nav } from "./helpers"

const QUIET_MS = 400

// The pages `src/app/nav/pageReads.ts` names.
const WARMED = [
  "/",
  "/traces",
  "/people",
  "/guardrails",
  "/routing",
  "/models",
  "/tools",
  "/mcp-servers",
  "/keys",
]

/** Every script and API read this page has asked for, in order. */
function recordRequests(page: Page) {
  const urls: string[] = []
  const running = new Set<Request>()
  let changedAt = Date.now()
  page.on("request", (request) => {
    running.add(request)
    changedAt = Date.now()
    const { pathname } = new URL(request.url())
    const isRead = request.method() === "GET" && pathname.startsWith(API_ROOT)
    if (isRead || pathname.endsWith(".js")) urls.push(request.url())
  })
  const done = (request: Request) => {
    running.delete(request)
    changedAt = Date.now()
  }
  page.on("requestfinished", done)
  page.on("requestfailed", done)
  return {
    urls,
    settle: async () => {
      changedAt = Date.now()
      await expect
        .poll(() => running.size === 0 && Date.now() - changedAt > QUIET_MS, {
          timeout: 15_000,
        })
        .toBe(true)
    },
  }
}

// Asked for beside the page, which never waits on them: the first-run gate's
// reads, and the Create API key dialog a page with that button gets ready.
const BESIDE =
  /\/activation$|\/usage\/count\?|\/models\?workspace_id=|\/CreateKeyDialog-/

test.describe("the rail", () => {
  test("has a page's code and data before the press", async ({ page }) => {
    test.setTimeout(120_000)
    // Held still, because a page's window starts on the minute.
    await page.clock.setFixedTime(new Date())
    await login(page)
    const requests = recordRequests(page)

    for (const path of WARMED) {
      await test.step(path, async () => {
        requests.urls.length = 0
        // A page off the row under test, inside the same rail.
        await page.goto(path === "/routing" ? "/keys" : "/routing")
        const row = nav(page).locator(`a[href="${path}"]`)
        await expect(row).toBeVisible()
        await requests.settle()

        await row.hover()
        await requests.settle()
        const before = new Set(requests.urls)

        await row.click()
        await expect(page).toHaveURL((url) => url.pathname === path)
        await requests.settle()
        expect
          .soft(
            requests.urls.filter(
              (url) => !before.has(url) && !BESIDE.test(url),
            ),
            `${path} asked for these only once opened (nav/pageReads.ts)`,
          )
          .toEqual([])
      })
    }
  })

  test("reads nothing for a pointer sweeping across it", async ({ page }) => {
    await page.clock.install()
    await login(page)
    const requests = recordRequests(page)
    await page.goto("/routing")
    const rows = nav(page).locator("a")
    await expect(rows.first()).toBeVisible()
    await requests.settle()
    requests.urls.length = 0

    const first = await rows.first().boundingBox()
    const last = await rows.last().boundingBox()
    if (!first || !last) throw new Error("the rail has no rows")
    // Stopped, so a slow runner cannot make a crossing look like a rest.
    await page.clock.pauseAt(new Date(Date.now() + 1_000))
    await page.mouse.move(first.x + 40, first.y - 10)
    await page.mouse.move(last.x + 40, last.y + last.height + 10, { steps: 12 })
    await page.clock.resume()
    await requests.settle()
    expect(requests.urls.filter((url) => url.includes(API_ROOT))).toEqual([])
  })
})
