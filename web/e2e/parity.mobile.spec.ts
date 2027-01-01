import { expect, type Page, test } from "@playwright/test"

import { gotoRoute, login, pageHeading, table } from "./helpers"

// The screenshot suite's phone (see web/playwright.config.ts), so a coarse
// pointer sizes the controls up the way it does on a device: the pager's 44px
// arrows are part of what has to fit.
test.use({
  viewport: { width: 390, height: 844 },
  isMobile: true,
  hasTouch: true,
  deviceScaleFactor: 3,
})

/**
 * How far the page's content reaches past the viewport, in CSS pixels.
 *
 * Measured on `main` as well as the document because `main` hides horizontal
 * overflow as a backstop: the page would no longer pan, so only `scrollWidth`
 * still shows that something is too wide. A table's own scroller contains its
 * overflow, so a wide table that scrolls as it should reads zero here.
 */
async function horizontalOverflow(page: Page): Promise<number> {
  return page.evaluate(() => {
    const overflow = (element: Element) =>
      element.scrollWidth - element.clientWidth
    const main = document.getElementById("main-content")
    return Math.max(
      overflow(document.documentElement),
      main ? overflow(main) : 0,
    )
  })
}

const PAGES = [
  {
    route: "/",
    heading: "Activity",
    // The figures and the breakdown table are the widest rows on the page.
    ready: async (page: Page) => {
      const main = page.getByRole("main")
      await expect(
        main
          .getByText(/^Spent(, \d+ days| this month)$/)
          .locator("xpath=following-sibling::span[1]"),
      ).toHaveText(/^\$/)
      await expect(
        main.locator('[aria-label^="Spend by "] li[data-key]').first(),
      ).toBeVisible()
    },
  },
  {
    route: "/traces",
    heading: "Traces",
    // The tab row and the chart are the widest rows on the page.
    ready: (page: Page) =>
      expect(
        page.getByRole("navigation", { name: "Traces views" }),
      ).toBeVisible(),
  },
  {
    route: "/settings",
    heading: "Gateway",
    ready: (page: Page) =>
      expect(page.getByRole("textbox").first()).toBeVisible(),
  },
  {
    route: "/requests",
    heading: "Traces",
    // A paginated table: the pager row is what could not wrap.
    ready: async (page: Page) => {
      await expect(table(page, "Activity log")).toBeVisible()
      await expect(
        page.getByRole("button", { name: /Last page/ }),
      ).toBeVisible()
    },
  },
  {
    route: "/admin/web-search",
    heading: "Web search",
    // Two tables of tools, each a card list at this width.
    ready: (page: Page) => expect(table(page, "Search tools")).toBeVisible(),
  },
] as const

test.describe("a phone-width page does not pan sideways", () => {
  for (const { route, heading, ready } of PAGES) {
    test(`${heading} (${route}) at 390px`, async ({ page }) => {
      await login(page)
      await gotoRoute(page, route)
      await expect(pageHeading(page, heading)).toBeVisible()
      await ready(page)
      expect(
        await horizontalOverflow(page),
        `${heading} is wider than the phone`,
      ).toBeLessThanOrEqual(0)

      // A reader's larger text setting, which is what pushed long unbroken
      // values past the edge.
      await page.evaluate(() => {
        document.documentElement.style.fontSize = "125%"
      })
      expect(
        await horizontalOverflow(page),
        `${heading} is wider than the phone at 125% text`,
      ).toBeLessThanOrEqual(0)
    })
  }
})

test("a tap on a wrapped terms link opens it", async ({ page, context }) => {
  // At this width the notice wraps; each link still takes its own tap. jsdom
  // cannot hit-test, so this is the only place that can see it.
  await page.route("**/v1/bootstrap", async (route) => {
    const response = await route.fetch()
    await route.fulfill({
      response,
      json: {
        ...(await response.json()),
        mail: "delivers",
        open_signup: true,
        terms_url: "https://example.com/terms",
        privacy_url: "https://example.com/privacy",
      },
    })
  })
  await context.route("https://example.com/**", (route) =>
    route.fulfill({ body: "" }),
  )
  await page.goto("/signup")
  await expect(page.getByText(/By signing up, you agree to the/)).toBeVisible()

  for (const [name, url] of [
    ["Terms of Service", "https://example.com/terms"],
    ["Privacy Policy", "https://example.com/privacy"],
  ] as const) {
    const link = await page.getByRole("link", { name }).boundingBox()
    if (!link) throw new Error(`${name} has no box`)
    const opened = context.waitForEvent("page")
    await page.touchscreen.tap(
      link.x + link.width / 2,
      link.y + link.height * 0.3,
    )
    const tab = await opened
    expect(tab.url()).toBe(url)
    await tab.close()
  }
})
