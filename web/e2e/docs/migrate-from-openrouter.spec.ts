import { expect, test } from "@playwright/test"

import { login, nav, openAccountMenu } from "../helpers"
import { docScreenshot } from "./fixtures"

// Only the Connect step is captured: reading an account calls OpenRouter,
// which nothing in this suite reaches, so the walk stops before Preview import.
test("import from OpenRouter", async ({ page }) => {
  await login(page)

  const menu = await openAccountMenu(page)
  await menu.getByRole("link", { name: "Organization settings" }).click()
  await nav(page).getByRole("link", { name: "Import", exact: true }).click()
  await expect(page.getByRole("heading", { name: "Import" })).toBeVisible()
  // The OpenRouter row's own "Import" button.
  await page.getByRole("button", { name: "Import from OpenRouter" }).click()

  const dialog = page.getByRole("dialog", { name: "Import from OpenRouter" })
  await expect(dialog).toBeVisible()
  await expect(
    dialog.getByLabel("OpenRouter API key", { exact: true }),
  ).toBeVisible()
  await expect(
    dialog.getByRole("button", { name: "Preview import" }),
  ).toBeVisible()

  await docScreenshot(page, "import-openrouter-connect")
})
