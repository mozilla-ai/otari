import { render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it } from "vitest"
import type { TraceSessionErrors } from "@/client"
import { traceSummary } from "@/tests/traceFixtures"
import { SessionErrors } from "./SessionErrors"

function group(overrides: Partial<TraceSessionErrors>): TraceSessionErrors {
  return {
    kind: "llm",
    error_class: "status_400",
    error_code: null,
    error_reason: null,
    count: 1,
    recovered: false,
    ...overrides,
  }
}

const realMatchMedia = window.matchMedia

function asPhone() {
  window.matchMedia = ((query: string) => ({
    matches: true,
    media: query,
    onchange: null,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
    addListener: () => undefined,
    removeListener: () => undefined,
    dispatchEvent: () => false,
  })) as typeof window.matchMedia
}

afterEach(() => {
  window.matchMedia = realMatchMedia
})

const errors = [
  group({ error_class: "status_429", count: 3, recovered: true }),
  group({ error_class: "status_502", recovered: true }),
  group({ error_class: "status_503", recovered: true }),
  group({
    error_class: "status_401",
    error_code: "provider_credential_rejected",
  }),
  group({ error_class: "status_412" }),
  group({ error_class: "status_400", error_code: "context_length_exceeded" }),
  group({ error_class: "status_500" }),
]

describe("SessionErrors", () => {
  it("leads with what failed the session and counts the rest", () => {
    render(<SessionErrors session={traceSummary({ errors })} />)

    const chips = ["Key rejected", "Account unavailable", "Context too long"]
    for (const label of chips) expect(screen.getByText(label)).toBeVisible()
    expect(screen.getByText("+3 more")).toHaveAttribute(
      "title",
      "Provider error, Rate limited × 3, recovered, Provider error × 2, recovered",
    )
  })

  it("writes a sentence on a phone, recovered failures last", () => {
    asPhone()
    render(
      <SessionErrors session={traceSummary({ errors: errors.slice(0, 4) })} />,
    )

    expect(
      screen.getByText(
        "Key rejected; recovered: Rate limited × 3, Provider error × 2",
      ),
    ).toBeVisible()
  })

  it("says when every failure was recovered", () => {
    asPhone()
    render(
      <SessionErrors session={traceSummary({ errors: errors.slice(0, 1) })} />,
    )

    expect(screen.getByText("Recovered: Rate limited × 3")).toBeVisible()
  })
})
