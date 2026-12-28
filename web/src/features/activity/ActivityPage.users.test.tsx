import { screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { ActivityPage } from "@/features/activity/ActivityPage"
import {
  entry,
  jsonResponse,
  listRequested,
  mockApi,
  renderPage,
} from "@/tests/activity"
import { organizationMember } from "@/tests/fixtures"

afterEach(() => {
  vi.restoreAllMocks()
})

const alice = organizationMember({
  user_id: "alice-user",
  attribution_user_id: "alice",
  full_name: "Alice Example",
})
const bob = organizationMember({
  organization_member_id: "om-bob",
  user_id: "bob-user",
  attribution_user_id: "bob",
  full_name: "Bob Example",
})

const headers = () =>
  screen.getAllByRole("columnheader").map((header) => header.textContent)

describe("ActivityPage User column", () => {
  it("is left out for one member", async () => {
    const { calls } = mockApi({
      rows: [entry({ user_id: "alice" })],
      members: [alice],
      callerId: "alice",
    })
    renderPage(<ActivityPage />, "/activity?range=24h")
    await listRequested(calls)
    await screen.findByText("gpt-4o")
    expect(headers()).not.toContain("User")
  })

  it("is drawn for two members", async () => {
    mockApi({ rows: [entry()], members: [alice, bob] })
    renderPage(<ActivityPage />, "/activity?range=24h")
    await screen.findByText("gpt-4o")
    expect(headers()).toContain("User")
  })

  it("is drawn when a request belongs to someone other than the viewer", async () => {
    mockApi({
      rows: [
        entry({ id: "r1", user_id: "alice" }),
        entry({ id: "r2", user_id: "gone-user" }),
      ],
      members: [alice],
      callerId: "alice",
    })
    renderPage(<ActivityPage />, "/activity?range=24h")
    await screen.findAllByText("gpt-4o")
    expect(headers()).toContain("User")
    expect(
      within(screen.getByRole("grid")).getByText("Alice Example"),
    ).toBeVisible()
  })

  it("is drawn when the roster cannot be read", async () => {
    const { mock } = mockApi({ rows: [entry()] })
    const answer = mock.getMockImplementation() as typeof fetch
    mock.mockImplementation(async (input, init) =>
      /\/organizations\/me\/members/.test(String(input))
        ? jsonResponse({ detail: "no" }, 403)
        : answer(input, init),
    )
    renderPage(<ActivityPage />, "/activity?range=24h")
    await screen.findByText("gpt-4o")
    await waitFor(() => expect(headers()).toContain("User"))
  })

  it("draws the table before the roster answers, then adds the column", async () => {
    const { mock } = mockApi({ rows: [entry()], members: [alice, bob] })
    const answer = mock.getMockImplementation() as typeof fetch
    let release: () => void = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    mock.mockImplementation(async (input, init) => {
      if (/\/organizations\/me\/members/.test(String(input))) await held
      return answer(input, init)
    })
    renderPage(<ActivityPage />, "/activity?range=24h")
    await screen.findByText("gpt-4o")
    expect(headers()).not.toContain("User")
    release()
    await waitFor(() => expect(headers()).toContain("User"))
  })
})
