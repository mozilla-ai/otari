import { screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { SessionsPage } from "@/features/traces/SessionsPage"
import { jsonResponse, mockApi, renderPage } from "@/tests/activity"
import { organizationMember } from "@/tests/fixtures"
import { traceSummary } from "@/tests/traceFixtures"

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

async function renderSessions(opts: Parameters<typeof mockApi>[0]) {
  const api = mockApi(opts)
  renderPage(<SessionsPage />, "/traces")
  const table = await screen.findByRole("grid", { name: "Sessions" })
  await within(table).findAllByRole("row", { name: /claude-code/ })
  return { ...api, table }
}

const headers = (table: HTMLElement) =>
  within(table)
    .getAllByRole("columnheader")
    .map((header) => header.textContent)

describe("SessionsPage User column", () => {
  it("is left out for one member", async () => {
    const { table } = await renderSessions({
      members: [alice],
      callerId: "alice",
      traces: [traceSummary({ user_id: "alice" })],
    })
    expect(headers(table)).not.toContain("User")
  })

  it("is drawn for two members", async () => {
    const { table } = await renderSessions({
      members: [alice, bob],
      traces: [traceSummary()],
    })
    expect(headers(table)).toContain("User")
  })

  it("is drawn when a session belongs to someone other than the viewer", async () => {
    const { table } = await renderSessions({
      members: [alice],
      callerId: "alice",
      traces: [
        traceSummary({ trace_id: "t-1", user_id: "alice" }),
        traceSummary({ trace_id: "t-2", user_id: "gone-user" }),
      ],
    })
    expect(headers(table)).toContain("User")
  })

  it("is drawn when the roster cannot be read", async () => {
    const { mock } = mockApi({ traces: [traceSummary()] })
    const answer = mock.getMockImplementation() as typeof fetch
    mock.mockImplementation(async (input, init) =>
      /\/organizations\/me\/members/.test(String(input))
        ? jsonResponse({ detail: "no" }, 403)
        : answer(input, init),
    )
    renderPage(<SessionsPage />, "/traces")
    const table = await screen.findByRole("grid", { name: "Sessions" })
    await waitFor(() => expect(headers(table)).toContain("User"))
  })

  it("draws the page before the roster answers, then adds the column", async () => {
    const { mock } = mockApi({
      members: [alice, bob],
      traces: [traceSummary()],
    })
    const answer = mock.getMockImplementation() as typeof fetch
    let release: () => void = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    mock.mockImplementation(async (input, init) => {
      if (/\/organizations\/me\/members/.test(String(input))) await held
      return answer(input, init)
    })
    renderPage(<SessionsPage />, "/traces")

    const table = await screen.findByRole("grid", { name: "Sessions" })
    await within(table).findAllByRole("row", { name: /claude-code/ })
    expect(headers(table)).not.toContain("User")
    release()
    await waitFor(() => expect(headers(table)).toContain("User"))
  })
})
