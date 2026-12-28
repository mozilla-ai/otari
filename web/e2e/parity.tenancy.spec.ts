import { expect, type Locator, type Page, test } from "@playwright/test"

import { API_ROOT } from "@/shared/api/client"
import {
  authHeaders,
  invitationTokenFor,
  joinFromInvitation,
  login,
  nav,
  openOrganization,
  organizationMemberId,
  pickOption,
  pressRowAction,
  rowMenuItem,
  tableRows,
} from "./helpers"

// The tenancy pages against a real gateway: the organization a first boot
// provisions, its members, and the workspaces under it. Each flow creates what it
// acts on and removes it again, so the file runs against a warm database and
// leaves the default organization and its default workspace as it found them.
test.describe.configure({ mode: "serial" })

const WORKSPACE = "parity-workspace"
const RENAMED_WORKSPACE = "parity-workspace-renamed"
const GUARDRAIL = "parity-lakera"
const PROFILE = "parity-injection"
// What provisioning names the bootstrap identity (OPERATOR_FULL_NAME in
// provisioning_service.py). It has no email address, which is the point: the
// local operator is a label, not a sign-in.
const OPERATOR = "Operator"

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

// Scoped to its group: the Workspace group has a "General" row too.
async function openOrganizationGeneral(page: Page): Promise<void> {
  await nav(page)
    .getByRole("region", { name: "Organization" })
    .getByRole("link", { name: "General", exact: true })
    .click()
  await expect(
    page.getByRole("heading", { name: "Organization", exact: true }),
  ).toBeVisible()
}

// The value beside a term in the organization's detail list, the way
// `tileValue` reads the value beside a tile's label.
function organizationDetail(page: Page, term: string): Locator {
  return page
    .getByText(term, { exact: true })
    .locator("xpath=following-sibling::dd[1]")
}

// Renaming is a dialog away, and the dialog shows the name being replaced
// before it takes the one replacing it.
async function rename(page: Page, to: string): Promise<void> {
  await page.getByRole("button", { name: "Change organization name" }).click()
  // The title names the object, and the trigger and submit share the action.
  const dialog = page.getByRole("dialog", { name: "Organization name" })
  await expect(dialog.getByText("Current name")).toBeVisible()
  await dialog.getByLabel("New name").fill(to)
  await dialog.getByRole("button", { name: "Change organization name" }).click()
  await expect(dialog).toBeHidden()
}

function memberRow(page: Page, name: string | RegExp): Locator {
  return tableRows(page, "Organization members").filter({
    has: page.getByRole("rowheader", { name }),
  })
}

function invitationRow(page: Page, name: string | RegExp): Locator {
  return tableRows(page, "Invitations").filter({
    has: page.getByRole("rowheader", { name }),
  })
}

function guardrailRow(page: Page, table: string, name: string): Locator {
  return tableRows(page, table).filter({
    has: page.getByRole("rowheader", { name }),
  })
}

function workspaceRow(page: Page, name: string): Locator {
  return tableRows(page, "Workspaces").filter({
    has: page.getByRole("rowheader", { name }),
  })
}

test.describe("tenancy", () => {
  test("shows the organization a first boot provisioned, and renames it back", async ({
    page,
  }) => {
    await login(page)
    await openOrganization(page)
    await openOrganizationGeneral(page)

    // The master key names no user, so the first authenticated request
    // provisions this: one organization, one owner identity, one workspace.
    const name = organizationDetail(page, "Organization name")
    const original = ((await name.textContent()) ?? "").trim()
    expect(original).not.toBe("")

    // The page reads the name rather than offering it in an open box, so
    // nothing here can be renamed by a stray keystroke on arrival.
    await expect(page.getByRole("main").getByRole("textbox")).toHaveCount(0)

    await rename(page, "Parity Organization")
    await expect(name).toHaveText("Parity Organization")

    // The slug is set at creation and deliberately does not follow a rename,
    // which is what makes it safe to key anything off.
    await rename(page, original)
    await expect(name).toHaveText(original)
  })

  test("lists the operator as an undemotable owner", async ({ page }) => {
    await login(page)
    await openOrganization(page)
    await openPage(page, "Members & roles", "Members")

    // Scoped to the operator's own row rather than to a global count: this
    // gateway is shared with the flow below, which adds a member and leaves a
    // suspended one behind on a re-run.
    const operator = memberRow(page, OPERATOR)
    const role = operator.getByRole("button", {
      name: /Organization role for /,
    })
    await expect(role).toHaveText(/Owner/)
    // The last active owner cannot be demoted or removed: doing so would leave
    // the organization with nobody able to manage or delete it.
    await expect(role).toBeDisabled()
    // Refused, the item stays in the row's menu with its reason.
    await expect(await rowMenuItem(operator, "Remove")).toHaveAttribute(
      "aria-disabled",
      "true",
    )
    await page.keyboard.press("Escape")
    // Status is shown, not set: suspending is what Remove does, behind a
    // confirmation, and a suspended membership leaves the roster entirely.
    await expect(
      operator.getByRole("button", { name: /Status for / }),
    ).toHaveCount(0)
    await expect(operator.getByText("Active")).toBeVisible()
  })

  test("invites a member, emails a link that lets them in, gives them a role, and removes them", async ({
    browser,
    page,
  }) => {
    // Fresh per run: the invitee signs up against the invitation, and a second
    // run against the same gateway would find the account already registered.
    const email = `parity-member-${Date.now()}@example.com`
    // Read before the invite is issued, so a token from an earlier run against
    // the same mail sink is not mistaken for this one.
    const since = Date.now()
    await login(page)
    await openOrganization(page)
    await openPage(page, "Members & roles", "Members")

    await page.getByRole("button", { name: "Invite member" }).click()
    const inviteDialog = page.getByRole("dialog")
    await inviteDialog.getByLabel("Email address").fill(email)
    await pickOption(page, "Organization role", "Member", inviteDialog)
    // Scoped: the heading's trigger and the dialog's submit share the label.
    await inviteDialog.getByRole("button", { name: "Invite member" }).click()

    // Mail carries the link, so there is nothing to hand over and the only sign
    // it worked is the toast. The address then waits on its own list.
    await expect(
      page.getByText("Invitation sent", { exact: true }),
    ).toBeVisible()
    await page.getByRole("button", { name: "Invited" }).click()
    await expect(invitationRow(page, email)).toBeVisible()

    await joinFromInvitation(browser, {
      email,
      password: "parity-password",
      token: await invitationTokenFor(page.request, email, since),
    })

    await page.reload()
    const member = memberRow(page, email)
    await expect(member.getByText(/^active$/i)).toBeVisible()
    const role = member.getByRole("button", { name: /Organization role for / })
    await expect(role).toHaveText(/Member/)

    await pickOption(page, /Organization role for /, "Admin", member)
    // Granting admin reaches every workspace, so the picker asks first.
    await page.getByRole("button", { name: "Make admin" }).click()
    await expect(
      memberRow(page, email).getByRole("button", {
        name: /Organization role for /,
      }),
    ).toHaveText(/Admin/)

    // Removal suspends rather than deletes, and a suspended membership is not
    // listable, so the row leaves the members while the attribution behind it
    // survives.
    await pressRowAction(memberRow(page, email), "Remove")
    await page.getByRole("button", { name: "Remove member" }).click()
    await expect(memberRow(page, email)).toHaveCount(0)

    // Re-inviting the same address revives that membership rather than
    // starting a second one. It waits on the invited list until it is answered,
    // so the members table stays empty of it.
    await page.getByRole("button", { name: "Invite member" }).click()
    const reinviteDialog = page.getByRole("dialog")
    await reinviteDialog.getByLabel("Email address").fill(email)
    await reinviteDialog.getByRole("button", { name: "Invite member" }).click()
    await expect(
      page.getByText("Invitation sent", { exact: true }),
    ).toBeVisible()
    await expect(memberRow(page, email)).toHaveCount(0)
    await page.getByRole("button", { name: "Invited" }).click()
    await expect(invitationRow(page, email)).toHaveCount(1)

    // Leave the organization as this spec found it. The invitee's identity keeps
    // its password, so later specs see a sign-in screen offering both
    // credentials, which `login` handles.
    await pressRowAction(invitationRow(page, email), "Cancel invitation")
    await page.getByRole("button", { name: "Cancel invitation" }).click()
    await expect(invitationRow(page, email)).toHaveCount(0)
  })

  test("creates a workspace, renames it, and removes it", async ({ page }) => {
    await login(page)
    await openOrganization(page)
    await openPage(page, "Workspaces", "Workspaces")

    await page.getByRole("button", { name: "Create workspace" }).click()
    // Scoped: the heading's trigger and the dialog's submit both say "Create
    // workspace", so an unscoped press is ambiguous.
    const dialog = page.getByRole("dialog", { name: "New workspace" })
    await dialog.getByLabel("Name").fill(WORKSPACE)
    await dialog
      .getByLabel("Description (optional)")
      .fill("Created by the parity suite")
    await dialog.getByRole("button", { name: "Create workspace" }).click()

    const created = workspaceRow(page, WORKSPACE)
    await expect(created).toBeVisible()
    await expect(created).toContainText("Created by the parity suite")

    // Renamed on the workspace's own page, which its name opens.
    await created.getByRole("link", { name: WORKSPACE }).click()
    await page.getByLabel("Name").fill(RENAMED_WORKSPACE)
    await page.getByRole("button", { name: "Save" }).click()
    await expect(
      page.getByRole("heading", { name: RENAMED_WORKSPACE, level: 1 }),
    ).toBeVisible()
    await page
      .getByRole("main")
      .getByRole("link", { name: "Workspaces", exact: true })
      .click()

    const renamed = workspaceRow(page, RENAMED_WORKSPACE)
    await expect(renamed).toBeVisible()

    await pressRowAction(renamed, "Delete")
    await page.getByRole("button", { name: "Delete workspace" }).click()
    await expect(workspaceRow(page, RENAMED_WORKSPACE)).toHaveCount(0)
  })

  test("adds an organization member to the selected workspace from People", async ({
    browser,
    page,
  }) => {
    // An active member of the organization who is in no workspace: invited
    // with none, then accepted. Fresh per run, as the invite flow above is.
    const email = `parity-people-${Date.now()}@example.com`
    // Read before the invite is issued, so a token from an earlier run against
    // the same mail sink is not mistaken for this one.
    const since = Date.now()
    const invited = await page.request.post(
      `${API_ROOT}/organizations/me/member-invitations/bulk`,
      {
        headers: authHeaders,
        data: { emails: [email], role: "member", workspace_assignments: [] },
      },
    )
    expect(invited.status()).toBe(200)
    await joinFromInvitation(browser, {
      email,
      password: "parity-password",
      token: await invitationTokenFor(page.request, email, since),
    })
    // An invitation writes no membership, so the id to remove them by is read
    // from the organization once they have joined.
    const memberId = await organizationMemberId(page.request, email)
    try {
      await login(page)
      await openPage(page, "People", "People")
      await page.getByRole("button", { name: "Add people" }).click()
      const dialog = page.getByRole("dialog", { name: /^Add people to / })
      // Typed in full, the address resolves to the member who holds it.
      const field = dialog.getByRole("combobox", { name: "People" })
      await field.fill(email)
      await field.press("Enter")
      await expect(
        dialog.getByRole("list", { name: "People, selected" }),
      ).toContainText("In the organization")
      await dialog.getByRole("button", { name: /Workspace role$/ }).click()
      await page.getByRole("option", { name: /^Admin/ }).click()
      await dialog.getByRole("button", { name: "Add", exact: true }).click()

      const result = page.getByRole("dialog", { name: /^Added to / })
      await expect(result.getByText("Added", { exact: true })).toBeVisible()
      await result.getByRole("button", { name: "Done" }).click()

      // The list says the role they hold in this workspace, in a select that
      // changes it: Member applies at once, Viewer asks first.
      const row = tableRows(page, "People").filter({ hasText: email })
      const role = row.getByRole("button", { name: /Workspace role for / })
      await expect(role).toHaveText(/Admin/)
      await role.click()
      await page.getByRole("option", { name: "Member", exact: true }).click()
      await expect(role).toHaveText(/Member/)
      await role.click()
      await page.getByRole("option", { name: "Viewer", exact: true }).click()
      const confirm = page.getByRole("alertdialog")
      await expect(confirm).toContainText("stop working")
      await confirm.getByRole("button", { name: "Make viewer" }).click()
      await expect(role).toHaveText(/Viewer/)

      await pressRowAction(row, /Remove from workspace/)
      await page.getByRole("button", { name: "Remove from workspace" }).click()
      await expect(
        tableRows(page, "People").filter({ hasText: email }),
      ).toHaveCount(0)
    } finally {
      // Leave the organization as this spec found it.
      await page.request.delete(
        `${API_ROOT}/organizations/me/members/${memberId}`,
        { headers: authHeaders },
      )
    }
  })

  test("invites an address from People, lists it under Invited, and cancels it from Add people", async ({
    page,
  }) => {
    const email = `parity-invited-${Date.now()}@example.com`
    try {
      await login(page)
      await openPage(page, "People", "People")
      await page.getByRole("button", { name: "Add people" }).click()
      const dialog = page.getByRole("dialog", { name: /^Add people to / })
      const field = dialog.getByRole("combobox", { name: "People" })
      await field.fill(email)
      await field.press("Enter")
      await expect(
        dialog.getByRole("list", { name: "People, selected" }),
      ).toContainText("To be invited")
      await dialog.getByRole("button", { name: "Invite", exact: true }).click()
      const result = page.getByRole("dialog", { name: /^Added to / })
      await expect(result.getByText("Invited", { exact: true })).toBeVisible()
      await result.getByRole("button", { name: "Done" }).click()

      // Not a person until they accept: the address waits under Invited.
      await expect(
        tableRows(page, "People").filter({ hasText: email }),
      ).toHaveCount(0)
      await page.getByRole("button", { name: /^Invited \d+$/ }).click()
      await expect(invitationRow(page, email)).toBeVisible()

      // A second try says so before anything is sent, and can cancel it there.
      await page.getByRole("button", { name: "Add people" }).click()
      await field.fill(email)
      await field.press("Enter")
      await expect(
        dialog.getByRole("list", { name: "People, selected" }),
      ).toContainText("Already invited")
      await dialog
        .getByRole("button", { name: `Cancel invitation for ${email}` })
        .click()
      await page
        .getByRole("alertdialog")
        .getByRole("button", { name: "Cancel invitation" })
        .click()
      await expect(page.getByRole("alertdialog")).toBeHidden()
      // Checked again against the server: nothing holds the address now.
      await expect(
        dialog.getByRole("list", { name: "People, selected" }),
      ).toContainText("To be invited")
    } finally {
      // Leave the organization as this spec found it, whatever step failed.
      const listed = await page.request.get(
        `${API_ROOT}/organizations/me/member-invitations?email=${encodeURIComponent(email)}`,
        { headers: authHeaders },
      )
      if (listed.ok()) {
        for (const one of (await listed.json()).data as { id: string }[]) {
          await page.request.delete(
            `${API_ROOT}/organizations/me/member-invitations/${one.id}`,
            { headers: authHeaders },
          )
        }
      }
    }
  })

  test("an organization owner is a member of a workspace they were never added to", async ({
    browser,
    page,
  }) => {
    const stamp = Date.now()
    const workspace = `parity-unplaced-${stamp}`
    const ownerEmail = `parity-owner-${stamp}@example.com`
    const memberEmail = `parity-joiner-${stamp}@example.com`
    // Read before the invites are issued, so a token from an earlier run against
    // the same mail sink is not mistaken for one of these.
    const since = Date.now()
    const created = await page.request.post(`${API_ROOT}/workspaces`, {
      headers: authHeaders,
      data: { name: workspace },
    })
    expect(created.status()).toBe(201)
    const { id: workspaceId } = await created.json()
    const memberIds: string[] = []
    try {
      for (const [email, role] of [
        [ownerEmail, "owner"],
        [memberEmail, "member"],
      ]) {
        const invited = await page.request.post(
          `${API_ROOT}/organizations/me/member-invitations/bulk`,
          {
            headers: authHeaders,
            data: { emails: [email], role, workspace_assignments: [] },
          },
        )
        expect(invited.status()).toBe(200)
        await joinFromInvitation(browser, {
          email,
          password: "parity-password",
          token: await invitationTokenFor(page.request, email, since),
        })
        memberIds.push(await organizationMemberId(page.request, email))
      }

      const context = await browser.newContext()
      const ownerPage = await context.newPage()
      await ownerPage.addInitScript(() =>
        localStorage.setItem("otari.welcome.answered", "e2e"),
      )
      await ownerPage.goto("/")
      await ownerPage.getByLabel("Email").fill(ownerEmail)
      await ownerPage.locator('input[type="password"]').fill("parity-password")
      await ownerPage
        .getByRole("button", { name: "Sign in", exact: true })
        .click()

      await ownerPage.getByRole("button", { name: /^Switch workspace/ }).click()
      const menu = ownerPage.getByRole("dialog", {
        name: "Switch workspace or organization",
      })
      await expect(menu.getByText(/^Workspaces \(\d+\)$/)).toBeVisible()
      await menu.getByRole("button", { name: workspace, exact: true }).click()
      await expect(
        ownerPage.getByRole("button", {
          name: new RegExp(`^Switch workspace, currently ${workspace} `),
        }),
      ).toBeVisible()

      const told = await ownerPage.request.get(`${API_ROOT}/organizations/me`)
      expect(
        (await told.json()).workspaces.find(
          (one: { workspace_id: string }) => one.workspace_id === workspaceId,
        ),
      ).toMatchObject({ role: "admin", inherited: true })

      await openPage(ownerPage, "People", "People")
      await ownerPage.getByRole("button", { name: "Add people" }).click()
      const dialog = ownerPage.getByRole("dialog", {
        name: `Add people to ${workspace}`,
      })
      const field = dialog.getByRole("combobox", { name: "People" })
      await field.fill(memberEmail)
      await field.press("Enter")
      await dialog.getByRole("button", { name: "Add", exact: true }).click()
      const result = ownerPage.getByRole("dialog", { name: /^Added to / })
      await expect(result.getByText("Added", { exact: true })).toBeVisible()
      await result.getByRole("button", { name: "Done" }).click()
      await expect(
        tableRows(ownerPage, "People").filter({ hasText: memberEmail }),
      ).toHaveCount(1)
      await expect(
        tableRows(ownerPage, "People").filter({ hasText: ownerEmail }),
      ).toContainText("Organization owner")

      // The guide needs a model to call and an organization that has sent
      // nothing; this deployment has no provider and seeded requests.
      await ownerPage.route(/\/usage\/count(\?|$)/, (route) =>
        route.fulfill({ json: { total: 0 } }),
      )
      await ownerPage.route(/\/v1\/models\?/, (route) =>
        route.fulfill({
          json: { data: [{ id: "openai:gpt-4o-mini", object: "model" }] },
        }),
      )
      await ownerPage.goto("/")
      await expect(
        ownerPage.getByRole("heading", {
          name: "What will you use Otari for?",
        }),
      ).toBeVisible()
      await context.close()
    } finally {
      for (const memberId of memberIds) {
        await page.request.delete(
          `${API_ROOT}/organizations/me/members/${memberId}`,
          { headers: authHeaders },
        )
      }
      await page.request.delete(`${API_ROOT}/workspaces/${workspaceId}`, {
        headers: authHeaders,
      })
    }
  })

  test("defines a guardrail, mandates it, edits the mandate, and removes both", async ({
    page,
  }) => {
    await login(page)
    await openOrganization(page)
    await openPage(page, "Guardrails", "Guardrails")

    await page.getByRole("button", { name: "Configure guardrail" }).click()
    const setUp = page.getByRole("dialog", { name: "New guardrail" })
    await pickOption(
      page,
      "What do you want checked?",
      "Prompt injection",
      setUp,
    )
    await pickOption(page, "Which guardrail?", "Lakera Guard · Lakera", setUp)
    await setUp.getByLabel("Name").fill(GUARDRAIL)
    // No vendor is called here: whether the guardrail builds is not what this
    // flow checks, and CI has no Lakera account.
    await setUp.getByLabel("Api key").fill("parity-not-a-real-key")
    await setUp.getByRole("button", { name: "Configure guardrail" }).click()
    await expect(setUp).toBeHidden()
    const defined = guardrailRow(
      page,
      "Guardrails you have configured",
      GUARDRAIL,
    )
    await expect(defined).toContainText("Api key set")

    // Mandated nowhere: no workspace is chosen, so a guardrail that did not
    // build cannot refuse another spec's requests while it exists.
    await page.getByRole("button", { name: "Mandate a guardrail" }).click()
    const mandate = page.getByRole("dialog", { name: "Mandated guardrail" })
    await pickOption(page, "Guardrail", GUARDRAIL, mandate)
    await mandate.getByLabel("Profile a caller sends").fill(PROFILE)
    await mandate.getByRole("button", { name: "Mandate a guardrail" }).click()
    await expect(mandate).toBeHidden()
    const mandated = guardrailRow(page, "Where they run", PROFILE)
    await expect(mandated).toContainText(GUARDRAIL)

    // An edit of the mandate touches no secret, so the key stays set without
    // being typed again.
    await pressRowAction(mandated, `Edit ${PROFILE}`)
    const edit = page.getByRole("dialog", { name: "Mandated guardrail" })
    await pickOption(page, "Mode", "Block", edit)
    await edit.getByRole("button", { name: "Save mandate" }).click()
    await expect(edit).toBeHidden()
    await expect(mandated).toContainText("Block")
    await expect(defined).toContainText("Api key set")

    // Leave the organization as this spec found it: the mandate first, since
    // the definition cannot go while one still names it.
    await pressRowAction(mandated, `Remove ${PROFILE}`)
    await page.getByRole("button", { name: "Remove permanently" }).click()
    await expect(guardrailRow(page, "Where they run", PROFILE)).toHaveCount(0)
    await pressRowAction(defined, `Remove ${GUARDRAIL}`)
    await page.getByRole("button", { name: "Remove permanently" }).click()
    await expect(
      guardrailRow(page, "Guardrails you have configured", GUARDRAIL),
    ).toHaveCount(0)
  })

  test("leaves creating and switching to the scope switcher, and offers no delete", async ({
    page,
  }) => {
    await login(page)
    await openOrganization(page)
    await openOrganizationGeneral(page)

    // Creating an organization and moving between them are the scope switcher's,
    // which sits on the workspace rail and is replaced by the way back out on
    // this one, so neither control is here. Deleting one has no endpoint at all.
    await expect(
      page.getByRole("button", { name: /Create organization/ }),
    ).toHaveCount(0)
    await expect(page.getByRole("button", { name: "Switch" })).toHaveCount(0)
    await expect(
      page.getByRole("button", { name: /Delete organization/ }),
    ).toHaveCount(0)
  })
})
