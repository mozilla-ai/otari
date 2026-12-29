import { expect, type Page, test } from "@playwright/test"
import { API_ROOT } from "@/shared/api/client"
import { testActivity, testTools } from "@/tests/traceActivity"
import { gotoRoute, login, openNewActivity } from "./helpers"

const DAY = 86_400_000

const dayBefore = (time: number) =>
  new Date(time).setDate(new Date(time).getDate() - 1)

/** Two sessions today worth a block of their own, over twenty that are not. */
const today = () => {
  const now = Date.now() - 1000
  const session = (id: string, cost: number, at = now) => ({
    id,
    workspace: "research",
    calls: [
      { at, cost, model: "claude-opus-4-8", in: 2e6, task: `acme/${id}@fix` },
      { at, model: "gpt-5.4", in: 4e5, task: `acme/${id}@fix` },
    ],
  })
  return testActivity({
    start: now - 30 * DAY,
    sessions: [
      session("dearest", 60),
      session("second", 40),
      ...Array.from({ length: 20 }, (_, n) => session(`small-${n}`, 0.5)),
      session("before", 5, dayBefore(now)),
    ],
  })
}

const chart = (page: Page) => page.getByRole("slider", { name: /^Spent/ })

/** The middle of today's bar, so far up from its foot. */
async function onToday(page: Page, up: number) {
  const foot = 28
  const box = await chart(page).boundingBox()
  if (!box) throw new Error("the chart has no room")
  return [
    box.x + box.width * (6.5 / 7),
    box.y + box.height - foot - up,
  ] as const
}

test.beforeEach(async ({ page }) => {
  await login(page)
  const activity = today()
  await page.route(`**${API_ROOT}/**/traces/activity?**`, (route) =>
    route.fulfill({ json: activity }),
  )
  const tools = testTools([
    { session: "dearest", workspace: "research", tool: "Bash", at: Date.now() },
  ])
  await page.route(`**${API_ROOT}/**/traces/activity/tools?**`, (route) =>
    route.fulfill({ json: tools }),
  )
  await page.setViewportSize({ width: 1440, height: 1000 })
  await gotoRoute(page, "/?show=7d")
  await openNewActivity(page)
  await expect(chart(page)).toHaveAttribute("aria-valuetext", /^\$115\.00/)
})

test("a session of a day's bar opens in Traces", async ({ page }) => {
  await page.mouse.move(...(await onToday(page, 10)))
  await expect(page.getByText("Click to open in Traces")).toBeVisible()
  await page.mouse.click(...(await onToday(page, 10)))
  await expect(page).toHaveURL(
    /\/traces\?peek=dearest&peek_workspace=research$/,
  )
  await page.goBack()
  await expect(chart(page)).toBeVisible()
})

test("the small ones together show their day, and nothing moves", async ({
  page,
}) => {
  const tokens = page.getByRole("region", { name: "Tokens" })
  const before = await tokens.boundingBox()
  await page.mouse.click(...(await onToday(page, 65)))
  await expect(page.getByText("22 of 23 sessions")).toBeVisible()
  await expect(
    page.getByRole("region", { name: "Sessions" }).getByRole("list"),
  ).toHaveCount(1)
  expect(await tokens.boundingBox()).toEqual(before)
  await page.keyboard.press("Escape")
  await expect(page.getByText("22 of 23 sessions")).toHaveCount(0)
})

test("the day pointed at takes the room of Today beside it", async ({
  page,
}) => {
  const tokens = page
    .getByRole("region", { name: "Tokens" })
    .getByRole("slider")
  await expect(tokens).toContainText("Today")
  await tokens.focus()
  await page.keyboard.press("End")
  await expect(tokens).toContainText("Today")
  await page.keyboard.press("ArrowLeft")
  await expect(tokens).not.toContainText("Today")
  await expect(tokens).toContainText(/\w{3}, \w{3} \d/)
  await page.keyboard.press("Home")
  await expect(tokens).toContainText("Today")
})

test("a row says what was done, and its block the tokens of each model", async ({
  page,
}) => {
  const row = page
    .getByRole("region", { name: "Sessions" })
    .getByRole("listitem")
    .filter({ hasText: "dearest" })
  await expect(row).toContainText("fix1 command")
  // The pointer has to move before one it lands on: a tooltip is not opened after a key.
  await row.hover()
  await row.locator("svg").first().hover()
  const card = page.getByRole("tooltip")
  await expect(card).toHaveText("claude-opus-4-82.0Mgpt-5.4400K")
  await row.locator("svg").first().click()
  await expect(page).toHaveURL(
    /\/traces\?peek=dearest&peek_workspace=research$/,
  )
})
