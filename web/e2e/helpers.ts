import {
  type APIRequestContext,
  type APIResponse,
  type Browser,
  expect,
  type Locator,
  type Page,
  test,
} from "@playwright/test"
import { API_ROOT } from "@/shared/api/client"

// Matches web/e2e/otari.yml. The login step needs a known key.
export const MASTER_KEY = "e2e-master-key"

// Mirrors API_KEY_PREFIX in src/gateway/auth/models.py, which stamps every key
// the open-source format mints.
export const API_KEY_PREFIX = "tk-"
// The fingerprint the default adapter stores: the prefix plus seven random
// characters (FINGERPRINT_RANDOM_CHARS in src/gateway/adapters/api_key_format_adapter.py).
const FINGERPRINT_LENGTH = API_KEY_PREFIX.length + 7

// Independent of the UI helper so these assertions can catch its regressions.
export function expectedKeyFingerprint(key: string): string {
  return `${key.slice(0, FINGERPRINT_LENGTH)}${"•".repeat(8)}${key.slice(-4)}`
}

// Scope link lookups to the sidebar navigation landmark. The Overview landing
// page has tile-links whose names substring-collide with sidebar items
// ("Providers healthy", "No budgets configured"), so an unscoped
// getByRole("link", { name }) is ambiguous there.
// The sidebar specifically: a page's tab row is a navigation landmark too, so
// an unnamed query matches both.
export const nav = (page: Page): Locator =>
  page.getByRole("navigation", { name: "Sidebar" })

/**
 * The page's own title, scoped to the content pane.
 *
 * A nav group is a disclosure now, and HeroUI puts its trigger inside a heading
 * (`h3.disclosure__heading`), so the rail contributes headings of its own:
 * `getByRole("heading", { name: "Routing" })` matches the group's row as well as
 * the page's `h1` and fails strict mode with two elements. Scoping to `main` is
 * what `nav()` does in the other direction, and it stays right however the rail's
 * markup changes.
 *
 * Matched exactly, because the Budgets onboarding heading ("No budgets yet")
 * would otherwise also substring-match that page's title.
 */
export const pageHeading = (page: Page, name: string): Locator =>
  page.getByRole("main").getByRole("heading", { name, exact: true })

export async function login(page: Page): Promise<void> {
  // The e2e gateway offers otari.ai, so the operator's one-time welcome would
  // cover whatever a spec opens next.
  await page.addInitScript(() =>
    localStorage.setItem("otari.welcome.answered", "e2e"),
  )
  await page.goto("/")
  // Once any member holds a password (the tenancy spec's invitee does), the
  // screen offers both credentials and defaults to email and password.
  const field = page.locator('input[type="password"]')
  await expect(field.first()).toBeVisible()
  const useMasterKey = page.getByRole("button", { name: "Use your master key" })
  if (await useMasterKey.isVisible()) await useMasterKey.click()
  await field.fill(MASTER_KEY)
  await field.press("Enter")
  // Signed in is the sidebar or, where the first-run page is offered, that page:
  // it replaces the whole shell once its reads settle, so the sidebar may be
  // gone before the first poll sees it.
  await expect(
    nav(page)
      .getByRole("link", { name: "Activity" })
      .or(page.locator(".first-run")),
  ).toBeVisible()
}

// The dashboard authenticates with a session cookie, but the seeding and
// assertion helpers below talk to the management API directly as the master key,
// which the auth dependencies prefer over the cookie. That keeps them usable
// before `login` has run.
/**
 * Cross from the workspace rail onto the organization one.
 *
 * The two sidebars never render together, so a spec about an organization
 * destination has to enter that context first; the account menu's Organization
 * settings row is the only way in.
 */
export async function openOrganization(page: Page): Promise<void> {
  const menu = await openAccountMenu(page)
  await menu.getByRole("link", { name: "Settings", exact: true }).click()
  await expect(
    nav(page).getByRole("link", { name: "Members & roles" }),
  ).toBeVisible()
}

/**
 * Enter Settings and open its Deployment group, as an operator does.
 */
export async function openDeployment(page: Page): Promise<void> {
  const menu = await openAccountMenu(page)
  await menu.getByRole("link", { name: "Settings", exact: true }).click()
  const toggle = nav(page).getByRole("button", {
    name: "Deployment",
    exact: true,
  })
  // Already open when Settings lands on one of its pages.
  await expect(toggle).toBeVisible()
  if ((await toggle.getAttribute("aria-expanded")) !== "true") {
    await toggle.click()
  }
  await expect(
    nav(page).getByRole("link", { name: "Deployment budgets" }),
  ).toBeVisible()
}

/**
 * Open the account menu at the foot of the sidebar.
 *
 * The one way into Settings, whose pages a spec that only walks the workspace
 * rail never reaches.
 *
 * The trigger's accessible name carries whoever is signed in, so it is matched
 * on the prefix it always starts with rather than in full.
 */
export async function openAccountMenu(page: Page): Promise<Locator> {
  await page.getByRole("button", { name: /^Account:/ }).click()
  const menu = page.getByRole("dialog", { name: "Account" })
  await expect(menu).toBeVisible()
  return menu
}

/**
 * Expand a sidebar group and open one of the destinations nested under it.
 *
 * Settings' Providers nests its pages, so its row expands rather
 * than navigating; a spec reaching a child has to open the group first.
 * Idempotent on an already-open group, which is what arriving from a child
 * route leaves.
 */
export async function openNested(
  page: Page,
  group: string,
  child: string,
): Promise<void> {
  const toggle = nav(page).getByRole("button", { name: group, exact: true })
  if ((await toggle.getAttribute("aria-expanded")) !== "true") {
    await toggle.click()
  }
  await nav(page).getByRole("link", { name: child, exact: true }).click()
}

/** Open a rail row. The name is spelled at the call site so the docs check sees it. */
export async function openRow(page: Page, row: string): Promise<void> {
  await nav(page).getByRole("link", { name: row, exact: true }).click()
}

/**
 * Open a rail row, then one of the entries its page lists: a tool under Tools.
 * The entry opens a page titled by its name, which is what is waited on. The
 * names are spelled at the call site so the docs check sees them.
 */
export async function openListed(
  page: Page,
  row: string,
  entry: string,
): Promise<void> {
  await openRow(page, row)
  await page
    .getByRole("main")
    .getByRole("link", { name: new RegExp(`^${escapeRegExp(entry)}`) })
    .first()
    .click()
  await expect(pageHeading(page, entry)).toBeVisible()
}

/**
 * A table row's actions are one three-dot menu (`RowActionRow` or `RowMenu`). Opens the
 * menu inside `scope` (a row, or anything holding several rows) that has an
 * item named `name`, and returns that item, left open. Names match the way
 * Playwright matches any name: a case-insensitive substring unless `exact`.
 * An item's name is the action's `ariaLabel` when it has one ("Remove
 * openai"), else its label as the menu shows it ("Edit…").
 */
export async function rowMenuItem(
  scope: Locator,
  name: string | RegExp,
  options: { exact?: boolean } = {},
): Promise<Locator> {
  const page = scope.page()
  // `RowActionRow`'s trigger, or `RowMenu`'s, which names its row.
  const triggers = scope.getByRole("button", {
    name: /^(Row actions|Actions for )/,
  })
  await triggers.first().waitFor()
  const count = await triggers.count()
  for (let index = 0; index < count; index++) {
    await triggers.nth(index).click()
    const item = page
      .getByRole("menu")
      .getByRole("menuitem", { name, ...options })
    if ((await item.count()) > 0) return item
    await page.keyboard.press("Escape")
    await expect(page.getByRole("menu")).toHaveCount(0)
  }
  throw new Error(`No row menu holds an item named ${String(name)}`)
}

/** Opens a row's menu and presses its item named `name`. */
export async function pressRowAction(
  row: Locator,
  name: string | RegExp,
  options: { exact?: boolean } = {},
): Promise<void> {
  await (await rowMenuItem(row, name, options)).click()
}

export const authHeaders = {
  Authorization: `Bearer ${MASTER_KEY}`,
  "Content-Type": "application/json",
} as const

/**
 * Retire the first-request setup guide for every workspace on the deployment.
 *
 * A fixture step, not a flow: the guide is offered until a *gateway* request in
 * the workspace succeeds, and the suite's usage is imported rather than served,
 * so without this it opens in place of the Overview every later spec reads.
 * Permanent and idempotent server-side, so calling it on a warm database is
 * fine.
 */
export async function dismissSetupGuide(page: Page): Promise<void> {
  const listed = await page.request.get(
    `${API_ROOT}/workspaces?skip=0&limit=1000`,
    {
      headers: authHeaders,
    },
  )
  await expectOk(listed, "list workspaces")
  const { data, count } = (await listed.json()) as {
    data: { id: string }[]
    count: number
  }
  // One page, and the endpoint's own total says whether that was all of them.
  // A silent short page would leave a workspace still being offered the guide,
  // which surfaces as an unexplained card on top of a later spec's page rather
  // than as a failure here.
  expect(
    data.length,
    `listed ${data.length} of ${count} workspaces on one page`,
  ).toBe(count)
  for (const workspace of data) {
    const dismissed = await page.request.post(
      `${API_ROOT}/workspaces/${workspace.id}/activation/dismiss`,
      { headers: authHeaders },
    )
    await expectOk(dismissed, `dismiss the setup guide in ${workspace.id}`)
  }
}

// Open a client route directly: a reload of that address, so its query string
// is what `useUrlState` reads.
export async function gotoRoute(page: Page, route: string): Promise<void> {
  await page.goto(route)
}

/** Swaps Activity for its new page, once it is there to hear the key. */
export async function openNewActivity(page: Page): Promise<void> {
  await page.getByRole("heading", { name: "Activity" }).waitFor()
  await page.keyboard.press("n")
}

// Fail with the server's own body rather than a bare status code: a 422 from the
// content-free ingest schema names the offending field, and losing that turns a
// seeding typo into an unexplained assertion failure three tests later.
export async function expectOk(
  response: APIResponse,
  what: string,
): Promise<void> {
  expect(
    response.ok(),
    `${what}: ${response.status()} ${await response.text()}`,
  ).toBe(true)
}

// ---------- invitations ----------

// Mailpit's API, on the port docker-compose.yml's `mail` profile maps unless the
// environment says where it is.
const INBOX = `${process.env.E2E_MAILPIT_URL ?? "http://127.0.0.1:8025"}/api/v1`

// The send is a background poll every 30 seconds that sleeps before its first
// step (POLL_SECONDS in src/gateway/services/organizations/_delivery.py), so a
// message is owed well after the invite answers.
const INBOX_WAIT = 45_000

interface InboxMessage {
  ID: string
  To: { Address: string }[]
  Created: string
}

async function tokenInInbox(
  request: APIRequestContext,
  email: string,
  since: number,
): Promise<string> {
  const listed = await request.get(`${INBOX}/messages?limit=200`)
  if (!listed.ok()) {
    return ""
  }
  const { messages } = (await listed.json()) as { messages: InboxMessage[] }
  // Newest first, as Mailpit lists them, so a resend's token is found before the
  // one it replaced.
  for (const one of messages) {
    const addressed = one.To.some(
      (to) => to.Address.toLowerCase() === email.toLowerCase(),
    )
    if (!addressed || Date.parse(one.Created) < since) {
      continue
    }
    const body = await request.get(`${INBOX}/message/${one.ID}`)
    if (!body.ok()) {
      continue
    }
    const { Text } = (await body.json()) as { Text: string }
    const found = /accept-invitation#token=([\w.-]+)/.exec(Text)
    if (found) {
      return found[1]
    }
  }
  return ""
}

/**
 * The token from the invitation sent to `email`, waiting for it to arrive.
 *
 * The invitation row keeps only the token's hash, so its inbox is the only place
 * the token itself exists. `since` is read before the invite is issued, because
 * the sink outlives a run and an earlier token for the same address names an
 * invitation this run's database does not hold.
 */
export async function invitationTokenFor(
  request: APIRequestContext,
  email: string,
  since: number,
): Promise<string> {
  // One wait can outlast the default budget on its own, and a test may wait
  // twice, so the cost is declared here rather than at each call site.
  test.slow()
  let token = ""
  await expect
    .poll(
      async () => {
        token = await tokenInInbox(request, email, since)
        return token
      },
      {
        message: `no invitation reached ${email}`,
        timeout: INBOX_WAIT,
        intervals: [500, 1000],
      },
    )
    .not.toBe("")
  return token
}

/**
 * Put the account that holds `email` in the organization that invited it.
 *
 * Signing up against the invitation verifies the address, because the link
 * reached that mailbox, so the account can sign in at once. Accepting is bound
 * to a session holding the invited address, so this takes one in a context of
 * its own and leaves the caller's session alone.
 */
export async function joinFromInvitation(
  browser: Browser,
  {
    email,
    password,
    token,
  }: { email: string; password: string; token: string },
): Promise<void> {
  const joining = await browser.newContext()
  try {
    // An account outlives the membership a run removed, so PLAYWRIGHT_REUSE_SERVER
    // keeps one that signs in already. Signing up again would be refused.
    const existing = await joining.request.post(`${API_ROOT}/auth/session`, {
      data: { email, password },
    })
    if (!existing.ok()) {
      await expectOk(
        await joining.request.post(`${API_ROOT}/auth/signup`, {
          data: { email, password, invite: token, terms_accepted: true },
        }),
        `sign ${email} up`,
      )
      await expectOk(
        await joining.request.post(`${API_ROOT}/auth/session`, {
          data: { email, password },
        }),
        `sign ${email} in`,
      )
    }
    await expectOk(
      await joining.request.post(`${API_ROOT}/invitations/accept`, {
        data: { token },
      }),
      `accept the invitation for ${email}`,
    )
  } finally {
    await joining.close()
  }
}

/**
 * What `DELETE /organizations/me/members/{id}` addresses this member by.
 *
 * Read from the members list because an invitation writes no membership, so
 * issuing one hands back no id to clean up by.
 */
export async function organizationMemberId(
  request: APIRequestContext,
  email: string,
): Promise<string> {
  const listed = await request.get(
    `${API_ROOT}/organizations/me/members?search=${encodeURIComponent(email)}`,
    { headers: authHeaders },
  )
  await expectOk(listed, `find ${email} in the organization`)
  const { data } = (await listed.json()) as {
    data: { email: string; organization_member_id: string }[]
  }
  const member = data.find((one) => one.email === email)
  if (member === undefined) {
    throw new Error(`${email} is not a member of this organization`)
  }
  return member.organization_member_id
}

// ---------- filters ----------

// An applied filter renders as a chip carrying its dimension and value, whatever
// set it. This is the assertion that a filter was actually applied rather than
// merely typed, and the ✕ that clears it hangs off the same pill.
export function filterChip(page: Page, label: string, value: string): Locator {
  return page
    .locator("span")
    .filter({ hasText: new RegExp(`^${escapeRegExp(`${label}:${value}`)}$`) })
    .first()
}

// Put a combobox's suggestion popover away, and wait until it is actually gone.
//
// This is not cosmetic. React-aria marks the rest of the page `aria-hidden` while
// a popover is open, so every `getByRole` outside it resolves to nothing: a table
// that is plainly on screen reads as zero rows, and a chip that was just added
// reads as absent. Blur as well as Escape, because these boxes open on focus and
// committing a value clears the query, which re-opens the list under the cursor.
export async function dismissComboBox(box: Locator): Promise<void> {
  await box.press("Escape")
  await box.blur()
  await expect(box).not.toHaveAttribute("aria-expanded", "true")
}

// The same, for a combobox inside a dialog. Two differences, and the second one
// is why this is a separate helper rather than a flag.
//
// No `blur()`: a modal contains focus, so it lands straight back on the box and
// the box re-opens on focus. Escape alone closes the popover.
//
// And the Escape is sent only when there is a popover to close. Otherwise it
// reaches the dialog, and a dirty form answers that by arming its
// unsaved-changes guard, which takes the submit out of the footer, so the next
// lookup fails on a missing button rather than on the real cause. The wait
// cannot prevent that: a closed popover satisfies it instantly, by which point
// the keystroke has already landed. It is kept for what it does cover, a
// popover that closes asynchronously.
//
// The check and the press still race: the popover can close on its own
// between them (it does while a slow runner settles the typed value), and the
// Escape then arms the guard anyway. So a guard that appears right after the
// press is answered with Keep editing, which is the state the caller expects.
export async function dismissComboBoxInDialog(box: Locator): Promise<void> {
  if ((await box.getAttribute("aria-expanded")) === "true") {
    await box.press("Escape")
    const keepEditing = box.page().getByRole("button", { name: "Keep editing" })
    if (
      await keepEditing
        .waitFor({ state: "visible", timeout: 500 })
        .then(() => true)
        .catch(() => false)
    ) {
      await keepEditing.click()
    }
  }
  await expect(box).not.toHaveAttribute("aria-expanded", "true")
}

// Pick an option from a FilterSelect. It is a HeroUI Select, so the control is a
// button that opens a listbox popover: there is no native <select> to
// `selectOption` on, and the option is named by its visible label. React-aria
// names the trigger with the current value *and* the label, hence the suffix
// match, and the label is escaped on the way into the pattern: the dashboard
// ships labels with regex metacharacters in them ("Priced?"), which would
// otherwise compile to a pattern that quietly matches the wrong control rather
// than failing. Pass `scope` when several selects on the page share a label.
export async function pickOption(
  page: Page,
  label: string | RegExp,
  option: string,
  scope?: Locator,
): Promise<void> {
  const name =
    label instanceof RegExp
      ? label
      : new RegExp(`${label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`)
  await (scope ?? page).getByRole("button", { name }).click()
  await page.getByRole("option", { name: option, exact: true }).click()
}

// Commit a value into one of the multi-value filter comboboxes. They allow
// custom values, so Enter is what commits a typed id.
export async function addFilterValue(
  page: Page,
  label: string,
  value: string,
): Promise<void> {
  const box = page.getByRole("combobox", { name: label })
  await box.fill(value)
  await box.press("Enter")
  await dismissComboBox(box)
}

// ---------- tables ----------

// The shared DataTable is a react-aria table, which exposes itself as a `table`
// or as a `grid` depending on whether selection is on. Several pages render more
// than one, so a locator has to be scoped; scoping on the aria-label rather than
// on the role keeps one helper working for both shapes.
export function table(page: Page, ariaLabel: string): Locator {
  return page.locator(`[aria-label="${ariaLabel}"]`)
}

// Data rows only. The header is a `row` too, so it is excluded by requiring the
// row-header cell that every data row carries. An empty or loading table renders
// one such row as well, a colspan cell holding "Loading…" or its empty message,
// in a body react-aria marks `data-empty`. That body is excluded, or a wait for
// rows passes on the spinner and the next press lands on it.
export function tableRows(page: Page, ariaLabel: string): Locator {
  return table(page, ariaLabel)
    .locator("tbody:not([data-empty])")
    .getByRole("row")
    .filter({ has: page.getByRole("rowheader") })
}

// ---------- stat tiles ----------

// A stat tile renders its label and its value as sibling spans with no
// programmatic association between them, so the value is reached through the
// label. Scoped to `within` where a bare label would also match a table column
// header of the same name (Usage has both a "Requests" tile and a "Requests"
// column).
export function tileValue(
  page: Page,
  label: string,
  within?: Locator,
): Locator {
  return (within ?? page)
    .getByText(label, { exact: true })
    .locator("xpath=following-sibling::span[1]")
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
}
