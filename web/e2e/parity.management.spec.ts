import { expect, type Locator, type Page, test } from "@playwright/test"

import {
  API_KEY_PREFIX,
  dismissComboBoxInDialog,
  expectedKeyFingerprint,
  gotoRoute,
  login,
  nav,
  openAccountMenu,
  openDeployment,
  pageHeading,
  pressRowAction,
  rowMenuItem,
  tableRows,
} from "./helpers"
import { PARITY } from "./parity-data"

// Each flow creates the object it acts on and removes it again, so the file can
// run against a warm database and leaves the fixture the other specs read
// untouched. They still run in order: the suite is single-worker against one
// gateway either way.
test.describe.configure({ mode: "serial" })

const PROVIDER = "parity-provider"
const KEY_NAME = "parity-key"
const SERVICE_KEY_NAME = "parity-service-key"
const BUDGET = "parity-budget"
const POLICY = "parity-chain"

// Nothing is listening on the discard port, so a provider pointed at it fails to
// connect immediately and deterministically, with no network egress and no
// dependency on a name that has to resolve.
const UNREACHABLE = "http://127.0.0.1:9/v1"

async function openPage(
  page: Page,
  link: string,
  heading: string,
): Promise<void> {
  await nav(page).getByRole("link", { name: link, exact: true }).click()
  await expect(
    page.getByRole("heading", { name: heading, exact: true }),
  ).toBeVisible()
}

function row(page: Page, ariaLabel: string, name: string | RegExp): Locator {
  return tableRows(page, ariaLabel).filter({
    has: page.getByRole("rowheader", { name }),
  })
}

// The API keys list opens on active keys; a key switched off is listed under
// another State.
async function showEveryState(page: Page): Promise<void> {
  await page.getByRole("button", { name: /State$/ }).click()
  await page.getByRole("option", { name: "Every state" }).click()
}

// It opens on the operator's own keys as well, and a key issued to someone else
// through More options is one segment away. The radio itself is visually hidden
// behind its label, which is what a person presses.
async function showAllKeys(page: Page): Promise<void> {
  await page
    .getByRole("radiogroup", { name: "Whose keys" })
    .getByText("All keys", { exact: true })
    .click()
}

// A routing form's model pickers take any selector, so the value is typed rather
// than chosen. Their popover has to be put away afterwards or it aria-hides the
// controls below it, including the form's own submit.
//
// The in-dialog dismissal, because the Escape is the half that bites. The blur
// really is safe here, as the note this replaces said: the model box does not
// open on focus, so focus returning to it inside the modal leaves the popover
// shut. But `dismissComboBox` presses Escape unconditionally, and when the fill
// has already closed the popover that key travels on to the dialog, which
// answers a dirty form by arming its unsaved-changes guard. The guard takes the
// submit out of the footer, so the next press finds no "Create policy" and
// times out thirty seconds later, several lines below the line that caused it.
// Both recorded failures show "Unsaved changes · Keep editing · Discard" in the
// footer at the timeout. `dismissComboBoxInDialog` sends the key only while
// `aria-expanded` is true, which is the whole fix.
async function fillModelBox(
  page: Page,
  name: RegExp,
  value: string,
): Promise<void> {
  const box = page.getByRole("combobox", { name })
  await box.fill(value)
  await dismissComboBoxInDialog(box)
}

test.describe("hosted provider setup", () => {
  test("adds a provider, reports what testing it found, edits and removes it", async ({
    page,
  }) => {
    await login(page)
    // The deployment's own rail, entered from the account menu as an operator
    // reaches it.
    const menu = await openAccountMenu(page)
    await menu.getByRole("link", { name: "Deployment" }).click()
    await openPage(page, "Hosted providers", "Hosted providers")

    await page.getByRole("button", { name: "Add provider" }).first().click()
    const dialog = page.getByRole("dialog", { name: "Add hosted provider" })
    await dialog.getByRole("combobox", { name: "Provider" }).fill("OpenAI")
    await page.getByRole("option", { name: "OpenAI", exact: true }).click()
    await dialog.getByRole("textbox", { name: "Name" }).fill(PROVIDER)
    await dialog
      .getByRole("textbox", { name: "API base URL" })
      .fill(UNREACHABLE)
    await dialog.getByText("Serve models not on its list").click()
    await dialog.getByRole("button", { name: "Add provider" }).click()
    await expect(dialog).toBeHidden({ timeout: 30_000 })

    // Adding a provider opens its own page, where its test, edit and remove are.
    await expect(pageHeading(page, PROVIDER)).toBeVisible({ timeout: 30_000 })

    // Testing has to come back with a reported outcome, not just stop spinning:
    // an assertion that it merely does not say "Connected." would also pass if
    // the check never ran at all. Nothing is listening, so the outcome is a
    // failure, in whichever shape the page reports one.
    await page.getByRole("button", { name: `Test ${PROVIDER}` }).click()
    await expect(
      page.getByText(
        /Connection error\.|Connection failed\.|Could not list models|refused|connect/i,
      ),
    ).toBeVisible({ timeout: 30_000 })
    await expect(page.getByText("Connected.")).toHaveCount(0)

    await page.getByRole("button", { name: `Edit ${PROVIDER}` }).click()
    const editProvider = page.getByRole("dialog", {
      name: "Edit hosted provider",
    })
    await editProvider
      .getByRole("textbox", { name: "API base URL" })
      .fill("http://127.0.0.1:9/v2")
    await editProvider.getByRole("button", { name: "Save" }).click()
    // Wait on the frame, not on the button that was just pressed: the dialog
    // closes only in the mutation's onSuccess, and reloading earlier would
    // abort the PATCH.
    await expect(editProvider).toBeHidden({ timeout: 30_000 })

    // Reopening after a reload is what proves the edit was persisted rather
    // than only echoed back into a form that never closed.
    await page.reload()
    await page.getByRole("button", { name: `Edit ${PROVIDER}` }).click()
    await expect(
      editProvider.getByRole("textbox", { name: "API base URL" }),
    ).toHaveValue("http://127.0.0.1:9/v2")
    await editProvider.getByRole("button", { name: "Cancel" }).click()
    await expect(editProvider).toBeHidden()

    // The confirmation is a modal, so it names the provider rather than relying
    // on the page behind the backdrop to say which one this is about.
    await page.getByRole("button", { name: `Remove ${PROVIDER}` }).click()
    const confirmProvider = page.getByRole("alertdialog")
    await expect(confirmProvider).toContainText(PROVIDER)
    await confirmProvider
      .getByRole("button", { name: "Remove provider" })
      .click()
    // Removing it goes back to the list, where it is gone.
    await expect(pageHeading(page, "Hosted providers")).toBeVisible()
    await expect(hostedRow(page)).toHaveCount(0)
  })
})

function hostedRow(page: Page): Locator {
  return row(page, "Hosted providers", new RegExp(`^${PROVIDER}`))
}

const ROUTER_A = "parity-router-a"
const ROUTER_B = "parity-router-b"
// Never sent anywhere: the page stores it and the decision model is never asked.
const DECISION_KEY = "ts-parity-not-a-real-key-wxyz"

test.describe("subagent router setup", () => {
  test("adds routers, switches between them, never shows a key again, and removes them", async ({
    page,
  }) => {
    await login(page)
    const menu = await openAccountMenu(page)
    await menu.getByRole("link", { name: "Deployment" }).click()
    await openPage(page, "Subagent router", "Subagent router")
    await expect(page.getByText("No router added")).toBeVisible()

    async function add(model: string): Promise<void> {
      await page.getByRole("button", { name: "Add router" }).first().click()
      const dialog = page.getByRole("dialog", { name: "New router" })
      await dialog.getByRole("textbox", { name: "Model" }).fill(model)
      await dialog.getByLabel("API key", { exact: true }).fill(DECISION_KEY)
      await dialog
        .getByRole("textbox", { name: "Input, per 1M tokens (USD)" })
        .fill("0.15")
      await dialog.getByRole("button", { name: "Add router" }).click()
      await expect(dialog).toBeHidden({ timeout: 30_000 })
    }
    const serving = (model: string) =>
      page.getByRole("switch", { name: `Route with ${model}` })

    // The first one added is switched on; a later one waits.
    await add(ROUTER_A)
    await expect(serving(ROUTER_A)).toBeChecked()
    await add(ROUTER_B)
    await expect(serving(ROUTER_B)).not.toBeChecked()
    await expect(routerRow(page, ROUTER_B)).toContainText(
      "$0.15 in, $0 out per 1M tokens",
    )

    // One is on at a time: switching the second on switches the first off.
    await serving(ROUTER_B).click()
    await expect(serving(ROUTER_B)).toBeChecked()
    await expect(serving(ROUTER_A)).not.toBeChecked()

    // The edit names the stored key by its tail, and no part of the page
    // carries the key back.
    await pressRowAction(routerRow(page, ROUTER_A), `Edit ${ROUTER_A}`)
    const editRouter = page.getByRole("dialog", { name: "Edit router" })
    await expect(
      editRouter.getByLabel("API key", { exact: true }),
    ).toHaveAttribute(
      "placeholder",
      "Stored key ends in wxyz. Leave blank to keep it.",
    )
    await editRouter.getByRole("button", { name: "Cancel" }).click()
    await expect(editRouter).toBeHidden()
    await expect(page.locator("body")).not.toContainText(DECISION_KEY)

    for (const model of [ROUTER_A, ROUTER_B]) {
      await pressRowAction(routerRow(page, model), `Remove ${model}`)
      const confirmRouter = page.getByRole("alertdialog")
      await expect(confirmRouter).toContainText(model)
      await confirmRouter.getByRole("button", { name: "Remove router" }).click()
      await expect(routerRow(page, model)).toHaveCount(0)
    }
    await expect(page.getByText("No router added")).toBeVisible()
  })
})

function routerRow(page: Page, model: string): Locator {
  return row(page, "Subagent routers", new RegExp(`^${model}$`))
}

test.describe("api keys", () => {
  test("issues a key, and will not delete one until it is disabled", async ({
    page,
  }) => {
    await login(page)
    await openPage(page, "API keys", "API keys")

    // The page's own, not the rail's.
    await page
      .getByRole("main")
      .getByRole("button", { name: "Create API key" })
      .click()
    // Scoped from here on, because "Create API key" is now on screen twice:
    // the heading's trigger stays visible while the dialog is open, and the
    // labels rule makes the dialog's submit say the same words.
    const dialog = page.getByRole("dialog")
    await dialog.getByLabel("Name").fill(KEY_NAME)
    // The owner is the operator unless one is named under More options.
    await dialog.getByRole("button", { name: "More options" }).click()
    const ownerBox = dialog.getByPlaceholder("Pick a user, or type a new id…")
    await ownerBox.fill(PARITY.users.heavy)
    await dismissComboBoxInDialog(ownerBox)
    await dialog.getByRole("button", { name: "Create API key" }).click()

    // The secret is shown exactly once, behind an acknowledgement that is the
    // only way out: the dialog is `isDismissable={false}`, so Escape and the
    // close control are gone. The reveal keeps its own `role="alert"` inside
    // the dialog body, which is what the first two assertions read.
    const reveal = page.getByRole("alert", { name: /API key created/ })
    await expect(reveal).toBeVisible()
    await expect(reveal).toContainText("shown only once")
    const secretField = reveal.getByLabel("Secret key", { exact: true })
    await expect(secretField).toHaveValue(
      new RegExp(`^${API_KEY_PREFIX}.{7}•{8}.{4}$`),
    )
    const masked = await secretField.inputValue()
    await reveal.getByRole("button", { name: "Show Secret key" }).click()
    const secret = await secretField.inputValue()
    expect(secret).not.toContain("•")
    // The shape assertion above is all the concealed field can be held to
    // before the secret is known; now that it is, the stand-in is pinned to the
    // fingerprint of this key rather than of any key.
    expect(masked).toBe(expectedKeyFingerprint(secret))
    await reveal.getByRole("button", { name: "Hide Secret key" }).click()
    await expect(secretField).toHaveValue(masked)
    // Scoped to the dialog rather than to the reveal: the acknowledgement is
    // the dialog's own submit, in the footer, so it sits outside the alert
    // region the announcement covers.
    await dialog.getByRole("button", { name: /saved this key/i }).click()

    await showAllKeys(page)
    const key = row(page, "API keys", KEY_NAME)
    await expect(key).toContainText("Active")
    await expect(key).toContainText(PARITY.users.heavy)
    // Permanent delete is withheld while a key is live, so a caller in production
    // cannot be broken (and its audit trail erased) in a single click.
    await expect(await rowMenuItem(key, /^Delete/)).toBeDisabled()
    await page.keyboard.press("Escape")

    await pressRowAction(key, /^Disable/)
    // The list opens on active keys, so the disabled one leaves it.
    await expect(key).toHaveCount(0)
    await showEveryState(page)
    await expect(key).toContainText("Disabled")
    await expect(await rowMenuItem(key, /^Enable/)).toBeVisible()

    await page.getByRole("menuitem", { name: /^Delete/ }).click()
    // Scoped to the dialog rather than to `key`: the confirmation is a modal
    // now, outside the table entirely.
    const confirmKey = page.getByRole("alertdialog")
    await expect(confirmKey).toContainText(KEY_NAME)
    await confirmKey.getByRole("button", { name: "Delete permanently" }).click()
    await expect(row(page, "API keys", KEY_NAME)).toHaveCount(0)
  })

  test("caps a service key's end users and lists them", async ({ page }) => {
    await login(page)
    await openPage(page, "API keys", "API keys")

    // The page's own, not the rail's.
    await page
      .getByRole("main")
      .getByRole("button", { name: "Create API key" })
      .click()
    const dialog = page.getByRole("dialog")
    await dialog.getByLabel("Name").fill(SERVICE_KEY_NAME)
    await dialog.getByRole("button", { name: "More options" }).click()
    const ownerBox = dialog.getByPlaceholder("Pick a user, or type a new id…")
    await ownerBox.fill(PARITY.users.heavy)
    await dismissComboBoxInDialog(ownerBox)
    await dialog.getByText("Service key", { exact: true }).click()
    await dialog.getByRole("textbox", { name: "Max end users" }).fill("3")
    await dialog.getByRole("button", { name: "Create API key" }).click()
    await dialog.getByRole("button", { name: /saved this key/i }).click()

    await showAllKeys(page)
    const key = row(page, "API keys", SERVICE_KEY_NAME)
    await expect(key).toContainText("Service key")
    await pressRowAction(key, /^Edit/)
    const edit = page.getByRole("dialog", { name: "Edit API key" })
    await expect(
      edit.getByRole("textbox", { name: "Max end users" }),
    ).toHaveValue("3")
    await edit.getByRole("textbox", { name: "Max end users" }).fill("")
    await edit.getByRole("button", { name: "Save" }).click()
    await expect(edit).toBeHidden()

    await pressRowAction(key, /^Edit/)
    await expect(
      page
        .getByRole("dialog", { name: "Edit API key" })
        .getByRole("textbox", { name: "Max end users" }),
    ).toHaveValue("")
    await page.keyboard.press("Escape")

    await pressRowAction(key, /^End users/)
    const endUsers = page.getByRole("dialog", { name: "End users" })
    await expect(endUsers).toContainText("No end users yet.")
    // The footer's Close, not the header's icon of the same accessible name.
    await endUsers.getByRole("button", { name: "Close" }).last().click()
    await expect(endUsers).toBeHidden()

    await pressRowAction(key, /^Disable/)
    await expect(key).toHaveCount(0)
    await showEveryState(page)
    await expect(key).toContainText("Disabled")
    await pressRowAction(key, /^Delete/)
    await page
      .getByRole("alertdialog")
      .getByRole("button", { name: "Delete permanently" })
      .click()
    await expect(row(page, "API keys", SERVICE_KEY_NAME)).toHaveCount(0)
  })
})

test.describe("budgets", () => {
  test("creates a budget against a user, edits its limit, and removes it", async ({
    page,
  }) => {
    await login(page)
    await openDeployment(page)
    await openPage(page, "Deployment budgets", "Deployment budgets")

    await page.getByRole("button", { name: "Create budget" }).click()
    // Scoped: the heading's trigger and the dialog's submit both say "Create
    // budget", so an unscoped press is ambiguous.
    const dialog = page.getByRole("dialog")
    await dialog.getByLabel("Name (optional)").fill(BUDGET)
    await dialog.getByLabel("Spending limit (USD)").fill("25")
    // Assigning at creation is the path that makes a budget enforceable; a budget
    // with no users caps nothing.
    const owner = dialog.getByRole("combobox", {
      name: "Assign to people (optional)",
    })
    await owner.fill(PARITY.users.heavy)
    // Plain string, not a RegExp built from the id: an address is full of regex
    // metacharacters, so `.` would match any character and the pattern could pick
    // a neighbouring option. Playwright matches an accessible name by substring
    // here, which is what an aliased user's "id (alias)" label needs anyway.
    await page.getByRole("option", { name: PARITY.users.heavy }).click()
    await dismissComboBoxInDialog(owner)
    // The picked user becomes a removable chip, which is the form's own record of
    // who this budget will cap before it is submitted.
    await expect(
      dialog.getByRole("button", { name: `Remove ${PARITY.users.heavy}` }),
    ).toBeVisible()
    await dialog.getByRole("button", { name: "Create budget" }).click()

    const budget = row(page, "Budgets", BUDGET)
    await expect(budget).toContainText("$25.00")
    // One assigned user, which is also what turns the Usage cell from "No users
    // assigned" into a real spend-against-allocation reading.
    await expect(budget).not.toContainText("No users assigned")

    await pressRowAction(budget, "Edit")
    const editDialog = page.getByRole("dialog")
    await editDialog.getByLabel("Spending limit (USD)").fill("50")
    await editDialog.getByRole("button", { name: "Save" }).click()
    await expect(row(page, "Budgets", BUDGET)).toContainText("$50.00")

    // Reset history is a per-budget panel, not a page: it opens under the table
    // and names the budget it belongs to.
    await pressRowAction(row(page, "Budgets", BUDGET), "History")
    await expect(page.getByText(`Reset history: ${BUDGET}`)).toBeVisible()
    await page.getByRole("button", { name: "Close" }).click()

    // The confirmation names the budget it is about to drop rather than asking
    // in the abstract, which is half of why it is a modal: the row it names is
    // behind the backdrop.
    await pressRowAction(row(page, "Budgets", BUDGET), "Delete")
    const confirmBudget = page.getByRole("alertdialog")
    await expect(confirmBudget).toContainText(BUDGET)
    await confirmBudget
      .getByRole("button", { name: "Delete permanently" })
      .click()
    await expect(row(page, "Budgets", BUDGET)).toHaveCount(0)
  })
})

test.describe("fallback routing", () => {
  test("grows and shrinks a policy's failure chain", async ({ page }) => {
    await login(page)
    await nav(page).getByRole("link", { name: "Routing", exact: true }).click()
    await expect(pageHeading(page, "Routing")).toBeVisible()

    // `.first()` is the heading's action. An empty routing list also offers
    // the same words from its empty state, and a press has to name which.
    await page.getByRole("button", { name: "Create policy" }).first().click()
    // Scoped from here: the dialog's submit says "Create policy" too.
    const dialog = page.getByRole("dialog")
    await expect(dialog.getByRole("radio", { name: "Fallback" })).toBeChecked()
    await dialog.getByRole("button", { name: "Continue" }).click()
    await dialog.getByRole("textbox", { name: /^Name/ }).fill(POLICY)
    await fillModelBox(page, /^Main model/, "openai:gpt-4o")

    // The first backup row is there from the start; more are added one at a
    // time, in the order they are tried.
    await fillModelBox(page, /^Backup 1/, "anthropic:claude-3-5-haiku-latest")
    await dialog.getByRole("button", { name: "Add a backup" }).click()
    await fillModelBox(page, /^Backup 2/, "groq:llama-3.3-70b-versatile")
    await dialog.getByRole("button", { name: "Create policy" }).click()

    // The table lists the backups in order, so both chips are the assertion
    // that both were saved and not just the first.
    const policy = row(page, "Routing policies", POLICY)
    const backups = policy
      .getByRole("list", { name: "Backups" })
      .getByRole("listitem")
    await expect(backups).toHaveText([
      "claude-3-5-haiku-latest · Anthropic",
      "llama-3.3-70b-versatile · Groq",
    ])

    // Shrinking has to be possible too: a chain that could only grow would strand
    // an operator who added a candidate by mistake. Edit opens the policy's own
    // page, where the chain is a section with its own Save.
    await pressRowAction(policy, "Edit")
    await expect(pageHeading(page, POLICY)).toBeVisible()
    const fallbackTwo = page.getByRole("combobox", { name: /^Backup 2/ })
    await expect(fallbackTwo).toBeVisible()
    // Each backup's Remove names its row, so the press cannot land on another.
    await page.getByRole("button", { name: "Remove backup 2" }).click()
    await expect(page.getByRole("combobox", { name: /^Backup 2/ })).toHaveCount(
      0,
    )
    await page.getByRole("button", { name: "Save fallback chain" }).click()
    await expect(page.getByText("Unsaved changes")).toHaveCount(0)
    await page
      .getByRole("main")
      .getByRole("link", { name: "Routing", exact: true })
      .click()
    await expect(
      row(page, "Routing policies", POLICY)
        .getByRole("list", { name: "Backups" })
        .getByRole("listitem"),
    ).toHaveText(["claude-3-5-haiku-latest · Anthropic"])

    await pressRowAction(row(page, "Routing policies", POLICY), "Delete")
    const confirmPolicy = page.getByRole("alertdialog")
    await expect(confirmPolicy).toContainText(POLICY)
    await confirmPolicy.getByRole("button", { name: "Delete policy" }).click()
    await expect(row(page, "Routing policies", POLICY)).toHaveCount(0)
  })
})

// Two URL contracts the route table owes anyone holding an old link. Neither is
// reachable from the UI, so nothing else in the suite would notice them breaking.
test.describe("legacy routes", () => {
  test("redirects the retired aliases path and keeps a missing address visible", async ({
    page,
  }) => {
    await login(page)
    await expect(pageHeading(page, "Activity")).toBeVisible()

    // Aliases were folded into Routing, which lists them as the one-target
    // policies they are; the old path is a bookmark that still has to land.
    await gotoRoute(page, "/aliases")
    await expect(page).toHaveURL(/\/routing$/)
    await expect(pageHeading(page, "Routing")).toBeVisible()

    await gotoRoute(page, "/no-such-page")
    await expect(pageHeading(page, "Page not found")).toBeVisible()
    await expect(page).toHaveURL(/\/no-such-page$/)
    await expect(page.getByText("/no-such-page", { exact: true })).toBeVisible()
    await page.getByRole("link", { name: "Back to dashboard" }).click()
    await expect(page).toHaveURL(/:\d+\/$/)
  })
})
