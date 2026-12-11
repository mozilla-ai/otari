import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { useState } from "react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ImportPlan, OpenRouterKeyCheck } from "@/client"
import * as apiClient from "@/shared/api/client"
import { importPlan, managementPlan } from "@/tests/accountImport"
import { type FallbackChoice, initialFallback } from "./planSelection"
import { RoutingChoice } from "./RoutingChoice"

function Harness({
  plan,
  hasPastedProvider = false,
}: {
  plan: ImportPlan
  hasPastedProvider?: boolean
}) {
  const [choice, setChoice] = useState<FallbackChoice>(() =>
    initialFallback(plan),
  )
  return (
    <RoutingChoice
      plan={plan}
      choice={choice}
      onChange={setChoice}
      hasPastedProvider={hasPastedProvider}
      canPasteProvider={false}
    />
  )
}

function renderChoice(plan: ImportPlan, hasPastedProvider = false) {
  const client = new QueryClient({
    defaultOptions: { mutations: { retry: false } },
  })
  render(
    <QueryClientProvider client={client}>
      <Harness plan={plan} hasPastedProvider={hasPastedProvider} />
    </QueryClientProvider>,
  )
}

const SEPARATE: OpenRouterKeyCheck = {
  kind: "regular",
  label: "sk-or-v1-9c…9c4d",
  usable_for_fallback: true,
  limit_usd: "100.00",
  reset: "monthly",
}

const OPENROUTER = /^Connect OpenRouter/
const REACHES = {
  model: "openai/gpt-4o-mini",
  provider: "openai",
  priced: true,
}

beforeEach(() => {
  vi.clearAllMocks()
})
afterEach(() => {
  vi.restoreAllMocks()
})

describe("RoutingChoice", () => {
  it("asks how Otari reaches models, recommends connecting OpenRouter where nothing is reached, and says who bills", () => {
    renderChoice(importPlan())
    expect(
      screen.getByRole("radiogroup", {
        name: "How should Otari reach models?",
      }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("radio", { name: "Connect OpenRouter (recommended)" }),
    ).toBeChecked()
    expect(
      screen.getByText(
        "Models no other provider in Otari serves go through OpenRouter, billed to your OpenRouter credit.",
      ),
    ).toBeInTheDocument()
    expect(screen.getByText(/^With key/)).toHaveTextContent("••••a1b2")
    expect(screen.getByText(/^Otari stores/)).toHaveTextContent(
      "Otari stores ••••a1b2 for your organization to reach OpenRouter (its $50/month limit at OpenRouter applies). If it's revoked or runs out of credit, these calls fail.",
    )
    // One question, nothing nested under it but the separate key's field.
    expect(screen.queryByRole("switch")).not.toBeInTheDocument()
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument()
  })

  it("asks which OpenRouter key inside the Connect OpenRouter option only", async () => {
    const user = userEvent.setup()
    renderChoice(importPlan())
    const options = screen.getAllByRole("radio")
    const picker = screen.getByRole("button", { name: "Use a separate key" })
    // Between the first option and the second, not after the group.
    expect(
      options[0]?.compareDocumentPosition(picker) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
    expect(
      options[1]?.compareDocumentPosition(picker) &
        Node.DOCUMENT_POSITION_PRECEDING,
    ).toBeTruthy()
    await user.click(screen.getByRole("radio", { name: /Don't connect/ }))
    expect(
      screen.queryByRole("button", { name: "Use a separate key" }),
    ).not.toBeInTheDocument()
  })

  it("switches to a separate key and back to the pasted one", async () => {
    const user = userEvent.setup()
    renderChoice(importPlan())
    await user.click(screen.getByRole("button", { name: "Use a separate key" }))
    expect(screen.getByLabelText("Separate OpenRouter key")).toBeInTheDocument()
    // Nothing is checked yet, so nothing is said about what Otari stores.
    expect(screen.queryByText(/^Otari stores/)).not.toBeInTheDocument()
    await user.click(
      screen.getByRole("button", { name: "Use ••••a1b2 instead" }),
    )
    expect(
      screen.queryByLabelText("Separate OpenRouter key"),
    ).not.toBeInTheDocument()
    expect(screen.getByText(/^Otari stores/)).toBeInTheDocument()
  })

  it("keeps arrow keys in the separate key field from changing the route", async () => {
    const user = userEvent.setup()
    renderChoice(importPlan())
    await user.click(screen.getByRole("button", { name: "Use a separate key" }))
    const field = screen.getByLabelText("Separate OpenRouter key")
    await user.type(field, "sk-or-v1-x")
    await user.keyboard("{ArrowLeft}{ArrowDown}")
    expect(screen.getByRole("radio", { name: OPENROUTER })).toBeChecked()
  })

  it("says plainly that not connecting OpenRouter leaves the app with no model", async () => {
    const user = userEvent.setup()
    renderChoice(importPlan())
    await user.click(
      screen.getByRole("radio", { name: "Don't connect OpenRouter" }),
    )
    expect(
      screen.getByText("Your new keys can't call a model yet."),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/^Your app would stop working if you switched now\./),
    ).toBeInTheDocument()
    expect(screen.queryByText(/^Otari stores/)).not.toBeInTheDocument()
  })

  it("says the new keys reach the providers pasted on this review", async () => {
    const user = userEvent.setup()
    renderChoice(importPlan(), true)
    await user.click(
      screen.getByRole("radio", { name: "Don't connect OpenRouter" }),
    )
    expect(
      screen.getByText(
        "Your new keys call the providers whose keys you paste below. A model none of them serves fails.",
      ),
    ).toBeInTheDocument()
    expect(
      screen.queryByText("Your new keys can't call a model yet."),
    ).not.toBeInTheDocument()
    expect(
      screen.queryByText(/^Your app would stop working/),
    ).not.toBeInTheDocument()
  })

  it("offers, and defaults to, what the workspace already reaches", () => {
    renderChoice(
      importPlan({
        reachable_now: REACHES,
        fallback: {
          ...importPlan().fallback,
          connected_providers: ["openai"],
        },
      }),
    )
    // The default follows what the workspace reaches, not the plan's hint.
    expect(
      screen.getByRole("radio", {
        name: "Use providers already connected to Otari",
      }),
    ).toBeChecked()
    expect(
      screen.queryByRole("radio", { name: /Don't connect/ }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByRole("radio", { name: "Connect OpenRouter" }),
    ).toBeInTheDocument()
  })

  it("does not offer connected providers the workspace cannot reach a model through", () => {
    renderChoice(
      importPlan({
        reachable_now: null,
        fallback: {
          ...importPlan().fallback,
          connected_providers: ["openai"],
        },
      }),
    )
    expect(
      screen.queryByRole("radio", {
        name: "Use providers already connected to Otari",
      }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByRole("radio", { name: "Connect OpenRouter (recommended)" }),
    ).toBeChecked()
  })

  it("after a management scan, asks only for a regular key, and checks it inline", async () => {
    const spy = vi
      .spyOn(apiClient, "apiFetch")
      .mockResolvedValue(SEPARATE as never)
    const user = userEvent.setup()
    renderChoice(managementPlan())
    await user.click(screen.getByRole("radio", { name: OPENROUTER }))
    expect(
      screen.getByText(
        "A management key can't make calls. Add a regular OpenRouter key.",
      ),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Use a separate key" }),
    ).not.toBeInTheDocument()
    await user.type(
      screen.getByLabelText("Separate OpenRouter key"),
      "sk-or-v1-dedicated-demo-9c4d",
    )
    await user.click(screen.getByRole("button", { name: "Check key" }))
    expect(
      await screen.findByText(
        "A regular key with a $100/month limit at OpenRouter.",
      ),
    ).toBeInTheDocument()
    // The check passed and the button stays a button, not a grayed-out success.
    expect(screen.getByRole("button", { name: "Check key" })).toBeEnabled()
    expect(screen.getByText(/^Otari stores/)).toHaveTextContent("••••9c4d")
    expect(spy).toHaveBeenCalledWith(
      "/organizations/me/imports/openrouter/key-check",
      {
        method: "POST",
        body: JSON.stringify({ token: "sk-or-v1-dedicated-demo-9c4d" }),
      },
    )
  })

  it("drops a late check answer for a route no longer chosen", async () => {
    let answer: (value: unknown) => void = () => {}
    vi.spyOn(apiClient, "apiFetch").mockImplementation(
      () =>
        new Promise((resolve) => {
          answer = resolve
        }) as never,
    )
    const user = userEvent.setup()
    renderChoice(managementPlan())
    await user.click(screen.getByRole("radio", { name: OPENROUTER }))
    await user.type(
      screen.getByLabelText("Separate OpenRouter key"),
      "sk-or-v1-dedicated-demo-9c4d",
    )
    await user.click(screen.getByRole("button", { name: "Check key" }))
    expect(
      screen.getByRole("button", { name: "Checking…" }),
    ).toBeInTheDocument()
    await user.click(
      screen.getByRole("radio", {
        name: "Use providers already connected to Otari",
      }),
    )
    await act(async () => answer(SEPARATE))
    expect(
      screen.getByRole("radio", {
        name: "Use providers already connected to Otari",
      }),
    ).toBeChecked()
  })

  it("refuses a separate management key", async () => {
    vi.spyOn(apiClient, "apiFetch").mockResolvedValue({
      ...SEPARATE,
      kind: "management",
      usable_for_fallback: false,
    } as never)
    const user = userEvent.setup()
    renderChoice(managementPlan({ reachable_now: null }))
    await user.type(
      screen.getByLabelText("Separate OpenRouter key"),
      "sk-or-v1-mgmt-demo-77aa",
    )
    await user.click(screen.getByRole("button", { name: "Check key" }))
    expect(
      await screen.findByText(
        "A management key can't make calls. Paste a regular key.",
      ),
    ).toBeInTheDocument()
  })

  it("is one statement when the organization already sends requests through OpenRouter", () => {
    renderChoice(
      importPlan({
        fallback: { ...importPlan().fallback, already_configured: true },
      }),
    )
    expect(screen.queryByRole("radio")).not.toBeInTheDocument()
    expect(
      screen.getByText(
        "Otari already reaches OpenRouter with a key stored for your organization. Nothing changes.",
      ),
    ).toBeInTheDocument()
  })
})
