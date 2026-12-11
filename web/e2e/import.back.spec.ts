import { expect, type Page, test } from "@playwright/test"
import { API_ROOT } from "@/shared/api/client"
import {
  createdKey,
  importPlan,
  importResult,
  REGULAR_TOKEN,
} from "@/tests/accountImport"
import { login, nav, openOrganization } from "./helpers"

// The browser's own Back on the import dialog. A unit test cannot reach this:
// its router runs on memory history, where Back never moves an address before
// anything can ask. The import itself is answered in the browser, so nothing
// is written to the gateway and no OpenRouter is needed.

const IMPORT_ROOT = `${API_ROOT}/organizations/me/imports/openrouter`
const LEAVE_PROMPT =
  "Leave without saving your keys? Otari can't show them again."

async function answerImport(page: Page) {
  await page.route(`**${IMPORT_ROOT}/plan`, (route) =>
    route.fulfill({ json: importPlan() }),
  )
  await page.route(`**${IMPORT_ROOT}/apply`, (route) =>
    route.fulfill({
      // No model to test, so Done makes no call of its own.
      json: importResult({
        created_keys: [createdKey({ secret: "tk-e2e-import-back-secret" })],
        test: { ...importResult().test, model: null },
      }),
    }),
  )
}

/**
 * The import hub reached as someone gets there: a full load, an entry written
 * outside the router (as the pages in front of a session write theirs), then
 * the organization rail and its Import row. Returns the address before Import.
 */
async function toDone(page: Page): Promise<string> {
  await page.goto("/import")
  await expect(
    page.getByRole("main").getByRole("heading", { name: "Import" }),
  ).toBeVisible()
  await page.evaluate(() => window.history.pushState(null, "", "/import"))
  await openOrganization(page)
  const before = new URL(page.url()).pathname
  await nav(page).getByRole("link", { name: "Import", exact: true }).click()
  await page.getByRole("button", { name: "Import from OpenRouter" }).click()
  const dialog = page.getByRole("dialog", { name: "Import from OpenRouter" })
  await dialog.getByLabel("OpenRouter API key").fill(REGULAR_TOKEN)
  await dialog.getByRole("button", { name: "Preview import" }).click()
  await dialog.getByRole("button", { name: "Create 1 key" }).click()
  await expect(dialog.getByText("0 of 1 saved")).toBeVisible()
  return before
}

// A native prompt is part of the failure this spec is about, so any one fails it.
let nativePrompts: string[] = []

test.beforeEach(async ({ page, context }) => {
  nativePrompts = []
  await context.grantPermissions(["clipboard-read", "clipboard-write"])
  page.on("dialog", (native) => {
    nativePrompts.push(native.type())
    void native.dismiss()
  })
  await answerImport(page)
  await login(page)
})

test.afterEach(() => {
  expect(nativePrompts).toEqual([])
})

test("Back on Done with an unsaved key asks in the dialog and keeps the address", async ({
  page,
}) => {
  const before = await toDone(page)
  const dialog = page.getByRole("dialog", { name: "Import from OpenRouter" })

  await page.goBack()
  await expect(dialog.getByRole("alert")).toHaveText(LEAVE_PROMPT)
  await expect(page).toHaveURL(/\/import\?source=openrouter$/)
  const stay = dialog.getByRole("button", { name: "Stay and save keys" })
  await expect(stay).toBeFocused()

  await stay.click()
  await expect(dialog.getByRole("alert")).toHaveCount(0)
  await expect(
    dialog.getByRole("heading", { name: "Save your keys" }),
  ).toBeFocused()
  await expect(page).toHaveURL(/\/import\?source=openrouter$/)

  // Asked again on the next Back, and on one more while it asks.
  await page.goBack()
  await expect(dialog.getByRole("alert")).toHaveText(LEAVE_PROMPT)
  await page.goBack()
  await expect(dialog.getByRole("alert")).toHaveText(LEAVE_PROMPT)
  await expect(page).toHaveURL(/\/import\?source=openrouter$/)

  // Leaving goes where Back was going.
  await dialog.getByRole("button", { name: "Leave anyway" }).click()
  await expect(dialog).toHaveCount(0)
  await expect(page).toHaveURL(new RegExp(`${before}$`))
})

test("Back on Done once every key is saved closes without asking", async ({
  page,
}) => {
  const before = await toDone(page)
  const dialog = page.getByRole("dialog", { name: "Import from OpenRouter" })
  await dialog.getByRole("button", { name: /^Copy / }).click()
  await expect(dialog.getByText("1 of 1 saved")).toBeVisible()

  await page.goBack()
  await expect(dialog).toHaveCount(0)
  await expect(page).toHaveURL(new RegExp(`${before}$`))
})

test("A reload on a touched review asks first", async ({ page }) => {
  await page.goto("/import?source=openrouter")
  const dialog = page.getByRole("dialog", { name: "Import from OpenRouter" })
  await dialog.getByLabel("OpenRouter API key").fill(REGULAR_TOKEN)
  await dialog.getByRole("button", { name: "Preview import" }).click()
  // The radio is visually hidden behind its label, which is what a person presses.
  await dialog.getByText("Don't connect OpenRouter", { exact: true }).click()
  await expect(
    dialog.getByRole("radio", { name: "Don't connect OpenRouter" }),
  ).toBeChecked()

  await page.close({ runBeforeUnload: true })
  await expect.poll(() => nativePrompts).toEqual(["beforeunload"])
  // The one native prompt this spec expects.
  nativePrompts = []
})
