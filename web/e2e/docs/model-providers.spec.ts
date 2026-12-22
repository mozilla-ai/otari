import { expect, type Page, test } from "@playwright/test"

import {
  dismissComboBoxInDialog,
  gotoRoute,
  login,
  nav,
  openAccountMenu,
  pressRowAction,
} from "../helpers"
import { call, docScreenshot, listed } from "./fixtures"

const KEYS = ["production", "backup"] as const

/** Archive and delete the keys the walk added: a key is deleted once archived. */
async function cleanUp(page: Page): Promise<void> {
  const base = "/organizations/me/provider-keys"
  for (const key of await listed<{
    id: string
    name: string
    archived_at: string | null
  }>(page, base)) {
    if ((KEYS as readonly string[]).includes(key.name)) {
      if (!key.archived_at) {
        await call(page, "POST", `${base}/${key.id}/archive`)
      }
      await call(page, "DELETE", `${base}/${key.id}`)
    }
  }
}

async function openProviders(page: Page): Promise<void> {
  const menu = await openAccountMenu(page)
  await menu.getByRole("link", { name: "Settings", exact: true }).click()
  await nav(page)
    .getByRole("region", { name: "Organization" })
    .getByRole("button", { name: "Providers" })
    .click()
  await nav(page).getByRole("link", { name: "Inference" }).click()
}

// Each key's credential is fake: adding a key tries the provider for its model
// list and keeps the key when that fails.
test("add, choose and rotate provider keys", async ({ page }) => {
  // Two keys, a default, a workspace pin and an archive, against a cold gateway.
  test.setTimeout(60_000)
  await cleanUp(page)
  try {
    await login(page)
    await openProviders(page)

    for (const name of KEYS) {
      await page.getByRole("button", { name: "Add provider key" }).click()
      const dialog = page.getByRole("dialog")
      const provider = dialog.getByRole("combobox", { name: "Provider" })
      await provider.fill("OpenAI")
      await page.getByRole("option", { name: "OpenAI", exact: true }).click()
      await dismissComboBoxInDialog(provider)
      if (name === "production") {
        // The prefix is asked for only once the key has an endpoint of its own.
        const apiBase = dialog.getByLabel("API base URL")
        await apiBase.fill("https://llm.example.com/v1")
        await expect(dialog.getByLabel("Request prefix")).toBeVisible()
        await apiBase.fill("")
      }
      await dialog.getByLabel("Name").fill(name)
      await dialog.getByLabel("API key").fill("sk-docs-example-not-a-real-key")
      if (name === "production") {
        await docScreenshot(dialog, "manage-provider-keys-add")
      }
      await dialog.getByRole("button", { name: "Add provider key" }).click()
      await expect(dialog).toBeHidden()
    }

    // Pressed once both rows have landed: a press during the list's refetch is
    // dropped with the row it was delivered to.
    await expect(page.getByRole("row", { name: /backup/ })).toBeVisible()
    const production = page.getByRole("row", { name: /production/ })
    await pressRowAction(production, "Make default provider")
    await expect(production).toContainText("DEFAULT")
    await docScreenshot(page, "manage-provider-keys-list")

    // The steps send another workspace's pages through this list.
    await nav(page)
      .getByRole("region", { name: "Organization" })
      .getByRole("link", { name: "Workspaces" })
      .click()
    await expect(
      page
        .getByRole("main")
        .getByRole("link", { name: "Default workspace", exact: true }),
    ).toBeVisible()
    await nav(page)
      .getByRole("region", { name: "Workspace" })
      .getByRole("link", { name: "Model & provider access" })
      .click()
    // A provider's keys fold under one row until it is opened.
    await page.getByRole("button", { name: /^OpenAI 2 keys/ }).click()
    await expect(page.getByText("backup").first()).toBeVisible()
    await docScreenshot(page, "manage-provider-keys-workspace")

    await page.getByRole("button", { name: "More for openai / backup" }).click()
    await expect(
      page.getByRole("menuitem", { name: "Always use this key" }),
    ).toBeVisible()
    await page.keyboard.press("Escape")

    // Rotate a provider key: confirm on Sessions' Requests view, then archive
    // the old key.
    // Out of the organization rail, which has no Sessions, into the workspace.
    await gotoRoute(page, "/")
    await nav(page).getByRole("link", { name: "Traces" }).click()
    await page.getByRole("link", { name: "Requests", exact: true }).click()
    await openProviders(page)
    const old = page.getByRole("row", { name: /production/ })
    // Archive asks first, in a dialog once the row's menu has closed.
    await pressRowAction(old, "Archive")
    await page
      .getByRole("alertdialog", { name: "Archive?" })
      .getByRole("button", { name: "Archive" })
      .click()
    await expect(old).toBeHidden()
  } finally {
    await cleanUp(page)
  }
})
