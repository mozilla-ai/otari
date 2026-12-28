import { expect, test } from "@playwright/test"

import { login, nav, openAccountMenu, rowMenuItem } from "../helpers"
import { docScreenshot } from "./fixtures"

// The dialog is captured filled in and never submitted, so nothing is created.
test("create a workspace", async ({ page }) => {
  await login(page)
  const menu = await openAccountMenu(page)
  await menu.getByRole("link", { name: "Settings", exact: true }).click()
  await nav(page)
    .getByRole("region", { name: "Organization" })
    .getByRole("link", { name: "Workspaces" })
    .click()
  const workspace = page.getByRole("row", { name: /Default workspace/ })
  // The last workspace's Delete is there, refused: an organization keeps one.
  const remove = await rowMenuItem(workspace, /^Delete/)
  await expect(remove).toBeVisible()
  await expect(remove).toHaveAttribute("aria-disabled", "true")
  await page.keyboard.press("Escape")
  await docScreenshot(page, "manage-workspaces-list")

  await page.getByRole("button", { name: "Create workspace" }).click()
  const dialog = page.getByRole("dialog")
  await dialog.getByLabel("Name").fill("staging")
  await dialog
    .getByLabel("Description (optional)")
    .fill("Pre-production traffic")
  await expect(
    dialog.getByRole("button", { name: "Create workspace" }),
  ).toBeEnabled()
  await docScreenshot(dialog, "manage-workspaces-create")
})
