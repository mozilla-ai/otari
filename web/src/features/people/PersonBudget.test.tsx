import { Outlet } from "@tanstack/react-router"
import { screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { OwnSpendCeiling } from "@/client"
import { PersonBudget } from "@/features/people/PersonBudget"
import { ALL_READ, type PersonRow } from "@/features/people/people"
import { API_ROOT } from "@/shared/api/client"
import {
  organizationContext,
  organizationMember,
  organizationSpendCeiling,
  ownSpendCeiling,
} from "@/tests/fixtures"
import { AppProviders as Provider } from "@/tests/providers"
import { renderWithRouter } from "@/tests/router"

const WEI = organizationMember({
  organization_member_id: "om-wei",
  user_id: "login-wei",
  attribution_user_id: "user-wei",
  full_name: "Wei Zhang",
  role: "member",
})

const PERSON: PersonRow = {
  id: "om-wei",
  member: WEI,
  userId: "user-wei",
  name: "Wei Zhang",
  email: "",
  teams: ["Platform"],
  role: "member",
  workspaceRole: undefined,
  isInvited: false,
  isInvitationExpired: false,
  spend: 0,
  tokens: 0,
  spendRow: undefined,
  sessions: 0,
  refusals: 0,
  apiKeys: undefined,
  isOutsideView: false,
  unread: ALL_READ,
}

/** Wei's own limit, at `max_budget` with nothing spent yet. */
async function renderBudget(maxBudget: number) {
  const ceiling = organizationSpendCeiling({
    scope_type: "org_member",
    scope_id: "om-wei",
    name: "Wei, monthly",
    max_budget: maxBudget,
    current_spend: 0,
  })
  await renderWithRouter(
    <PersonBudget person={PERSON} ceilings={[ceiling]} />,
    {
      url: "/people/om-wei",
      shell: (
        <Provider>
          <Outlet />
        </Provider>
      ),
    },
  )
}

describe("PersonBudget", () => {
  it("says a $0 limit lets nothing be spent, not that the person is on pace", async () => {
    await renderBudget(0)
    await screen.findByRole("link", { name: "Wei, monthly" })
    expect(screen.queryByText(/On pace to stay under/)).toBeNull()
    expect(
      screen.getByText(
        "The limit is $0: nothing may be spent, so every request is refused.",
      ),
    ).toBeVisible()
  })

  it("says a limit with nothing spent yet is on pace", async () => {
    await renderBudget(40)
    expect(
      await screen.findByText("On pace to stay under the limit this period."),
    ).toBeVisible()
  })
})

describe("PersonBudget, read by a member", () => {
  afterEach(() => vi.restoreAllMocks())

  /** Wei's or Ada's page as Wei, a member, reads it. */
  async function renderAsWei(
    person: PersonRow,
    own: OwnSpendCeiling[] | "error",
  ): Promise<URL[]> {
    const asked: URL[] = []
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      asked.push(new URL(String(input), "http://test"))
      const path = String(input).slice(API_ROOT.length).split("?")[0]
      if (path === "/organizations/me") {
        return Response.json(
          organizationContext({
            role: "member",
            organization_member_id: "om-wei",
          }),
        )
      }
      if (path === "/organizations/me/spend-ceilings/mine") {
        return own === "error"
          ? Response.json({ detail: "boom" }, { status: 500 })
          : Response.json({ data: own, count: own.length })
      }
      return Response.json({ data: [], count: 0 })
    })
    await renderWithRouter(
      <PersonBudget person={person} ceilings={undefined} />,
      {
        url: `/people/${person.id}`,
        shell: (
          <Provider>
            <Outlet />
          </Provider>
        ),
      },
    )
    return asked
  }

  it("shows Wei the limit on himself, with nothing to open or change", async () => {
    await renderAsWei(PERSON, [
      ownSpendCeiling({
        scope_id: "om-wei",
        max_budget: 40,
        current_spend: 10,
      }),
    ])
    expect(await screen.findByText("$10.00 of $40.00 a week")).toBeVisible()
    expect(
      screen.getByText("The spend limit that applies to you."),
    ).toBeVisible()
    expect(screen.queryByRole("link")).toBeNull()
    expect(screen.queryByRole("button", { name: /spend limit/ })).toBeNull()
    expect(screen.queryByText(/Only owners and admins/)).toBeNull()
  })

  it("tells Wei when no limit is set on him", async () => {
    await renderAsWei(PERSON, [])
    expect(
      await screen.findByText("No spend limit is set on you."),
    ).toBeVisible()
  })

  it("says so when Wei's limits cannot be read", async () => {
    await renderAsWei(PERSON, "error")
    expect(
      await screen.findByRole("alert", {}, { timeout: 4000 }),
    ).toBeVisible()
  })

  it("shows a teammate only what the roster gives, and never asks for their limits", async () => {
    const ada: PersonRow = {
      ...PERSON,
      id: "om-ada",
      name: "Ada Lovelace",
      member: organizationMember({
        organization_member_id: "om-ada",
        full_name: "Ada Lovelace",
      }),
    }
    const asked = await renderAsWei(ada, [
      ownSpendCeiling({ scope_id: "om-wei" }),
    ])
    expect(
      await screen.findByText(/Only owners and admins can see/),
    ).toBeVisible()
    expect(
      asked.some((url) => url.pathname.endsWith("/spend-ceilings/mine")),
    ).toBe(false)
  })
})
