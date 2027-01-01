import { screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { useRequestGroups } from "@/shared/api/usage"
import { entry, mockApi, renderPage } from "@/tests/activity"
import { flushRouter } from "@/tests/router"
import { RecoveredNote } from "./RecoveredNote"

afterEach(() => {
  vi.restoreAllMocks()
})

const limited = entry({
  id: "a",
  request_group_id: "grp-1",
  provider: "deepseek",
  model: "deepseek-v3.2",
  status: "absorbed",
  status_code: 429,
  attempt_position: 1,
  cost: null,
})

const served = entry({
  id: "b",
  request_group_id: "grp-1",
  provider: "fireworks",
  model: "deepseek-v3.2",
  status: "success",
  attempt_position: 2,
  cost: 0.00043,
})

function LookupStatus() {
  return <p>lookup: {useRequestGroups(["grp-1"]).status}</p>
}

const noteAndLookup = (
  <>
    <RecoveredNote entry={limited} />
    <LookupStatus />
  </>
)

describe("RecoveredNote", () => {
  it("says which provider answered without assuming delivery", async () => {
    mockApi({ groupRows: [limited, served] })
    renderPage(<RecoveredNote entry={limited} />)
    await flushRouter()

    expect(
      await screen.findByText(
        "Fireworks AI answered the fallback attempt for $0.00043",
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText("Check what your client received before retrying."),
    ).toBeInTheDocument()
  })

  it("says nothing when no attempt of the request was served", async () => {
    mockApi({ groupRows: [limited, { ...served, status: "error" }] })
    renderPage(noteAndLookup)
    await flushRouter()
    expect(
      screen.queryByText(/answered the fallback attempt/),
    ).not.toBeInTheDocument()
    await screen.findByText("lookup: success")

    expect(
      screen.queryByText(/answered the fallback attempt/),
    ).not.toBeInTheDocument()
  })

  it("says nothing when the request's rows cannot be read", async () => {
    const { mock } = mockApi({ groupRows: [] })
    mock.mockImplementation(async () => new Response("boom", { status: 500 }))
    renderPage(noteAndLookup)
    await flushRouter()
    expect(
      screen.queryByText(/answered the fallback attempt/),
    ).not.toBeInTheDocument()
    await screen.findByText("lookup: error")

    expect(
      screen.queryByText(/answered the fallback attempt/),
    ).not.toBeInTheDocument()
  })
})
