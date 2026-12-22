import { type Browser, expect, type Page, test } from "@playwright/test"

import { API_ROOT } from "@/shared/api/client"

import {
  authHeaders,
  expectOk,
  invitationTokenFor,
  joinFromInvitation,
  nav,
  openAccountMenu,
} from "../helpers"
import { call, docScreenshot, listed } from "./fixtures"

const ADMIN = "dana@example.com"
const ADMIN_PASSWORD = "docs-admin-password"
const BUDGET = "Engineering monthly"
const CEILING = "Whole organization"

/**
 * Sign in as an organization admin, which is who docs/set-a-budget-and-ceiling.md
 * is written for. The master key signs in as the deployment operator, whose
 * screenshots would show the operator's rail around the same page.
 */
async function signInAsAdmin(page: Page, browser: Browser): Promise<void> {
  // Read before the invite is issued, so a token from an earlier run against the
  // same mail sink is not mistaken for this one.
  const since = Date.now()
  const invited = await page.request.post(
    `${API_ROOT}/organizations/me/member-invitations`,
    { headers: authHeaders, data: { email: ADMIN, role: "admin" } },
  )
  await expectOk(invited, "invite the admin")
  const token = await invitationTokenFor(page.request, ADMIN, since)
  await joinFromInvitation(browser, {
    email: ADMIN,
    password: ADMIN_PASSWORD,
    token,
  })
  await page.goto("/")
  await page.getByLabel("Email").fill(ADMIN)
  await page.getByLabel("Password").fill(ADMIN_PASSWORD)
  await page.getByRole("button", { name: "Sign in", exact: true }).click()
  await expect(nav(page).getByRole("link", { name: "Activity" })).toBeVisible()
}

/**
 * Remove what the walk created, so the behavioral specs sharing this database
 * never see it. The ceiling goes before its budget, which it holds.
 */
async function cleanUp(page: Page): Promise<void> {
  type Named = { name: string | null }
  const base = "/organizations/me"
  for (const ceiling of await listed<Named & { id: string }>(
    page,
    `${base}/spend-ceilings`,
  )) {
    if (ceiling.name === CEILING) {
      await call(page, "DELETE", `${base}/spend-ceilings/${ceiling.id}`)
    }
  }
  for (const budget of await listed<Named & { budget_id: string }>(
    page,
    `${base}/budgets`,
  )) {
    if (budget.name === BUDGET) {
      await call(page, "DELETE", `${base}/budgets/${budget.budget_id}`)
    }
  }
  for (const member of await listed<{
    email: string
    organization_member_id: string
  }>(page, `${base}/members?search=${encodeURIComponent(ADMIN)}`)) {
    if (member.email === ADMIN) {
      await call(
        page,
        "DELETE",
        `${base}/members/${member.organization_member_id}`,
      )
    }
  }
}

test("create a budget and a spend ceiling", async ({ browser, page }) => {
  try {
    await signInAsAdmin(page, browser)
    const menu = await openAccountMenu(page)
    await menu.getByRole("link", { name: "Settings", exact: true }).click()
    await nav(page)
      .getByRole("region", { name: "Organization" })
      .getByRole("link", { name: "Spend & budgets" })
      .click()

    await page.getByRole("button", { name: "Add budget" }).click()
    const budgetDialog = page.getByRole("dialog")
    await budgetDialog.getByLabel("Name").fill(BUDGET)
    await budgetDialog.getByLabel("Limit (USD)").fill("500")
    await expect(
      budgetDialog.getByRole("button", { name: /Resets/ }),
    ).toBeVisible()
    await budgetDialog
      .getByRole("button", { name: "Token and request limits" })
      .click()
    await expect(budgetDialog.getByLabel("Token limit")).toBeVisible()
    await docScreenshot(budgetDialog, "budgets-add-budget")
    await budgetDialog.getByRole("button", { name: "Add budget" }).click()
    await expect(budgetDialog).toBeHidden()

    await page.getByRole("button", { name: "Add ceiling" }).click()
    const ceilingDialog = page.getByRole("dialog")
    await expect(
      ceilingDialog.getByRole("button", { name: /Capping/ }),
    ).toBeVisible()
    await expect(
      ceilingDialog.getByRole("combobox", { name: "Provider instance" }),
    ).toBeVisible()
    await ceilingDialog.getByRole("button", { name: /Budget/ }).click()
    await page.getByRole("option", { name: BUDGET }).click()
    await ceilingDialog.getByLabel("Name").fill(CEILING)
    await docScreenshot(ceilingDialog, "budgets-add-ceiling")
    await ceilingDialog.getByRole("button", { name: "Add ceiling" }).click()
    await expect(ceilingDialog).toBeHidden()

    await expect(page.getByText(CEILING, { exact: true })).toBeVisible()
    await docScreenshot(page, "budgets-spend-and-budgets")
  } finally {
    await cleanUp(page)
  }
})
