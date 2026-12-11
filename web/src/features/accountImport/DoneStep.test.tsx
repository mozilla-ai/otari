import { QueryClient } from "@tanstack/react-query"
import { screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ImportResult } from "@/client"
import {
  holdFirstRun,
  isFirstRunHeld,
  readResumeStep,
  rememberResumeStep,
} from "@/features/firstRun/resume"
import {
  completionResponse,
  importPlan,
  importResult,
  MANAGEMENT_TOKEN,
  managementPlan,
} from "@/tests/accountImport"
import {
  CREATE,
  mockImportApi,
  renderImportHub,
  toReview,
} from "@/tests/importDialog"
import { DIALOG_TITLE } from "./OpenRouterImportDialog"

const NO_MODEL = {
  key_item_id: "key:prod-backend",
  model: null,
  priced: false,
  pricing_required: false,
  existing_key: false,
  only_route: false,
}

const FIRST_RUN_URL = "/import?source=openrouter&from=first-run"

/** The dialog on Done after the apply answers `result`. */
async function done(result: ImportResult, { url }: { url?: string } = {}) {
  mockImportApi({ apply: async () => result })
  const user = userEvent.setup()
  await renderImportHub({ url })
  await toReview(user)
  await user.click(screen.getByRole("button", { name: CREATE }))
  await screen.findByRole("heading", { name: "Save your keys" })
  return user
}

beforeEach(() => {
  vi.clearAllMocks()
})
afterEach(() => {
  vi.restoreAllMocks()
  sessionStorage.clear()
})

describe("Done", () => {
  it("lists the keys to save, the test call, then the code examples and the rest collapsed", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      completionResponse(undefined, { provider: "openrouter" }),
    )
    const user = await done(importResult())
    expect(
      screen.getByRole("dialog", { name: DIALOG_TITLE }),
    ).toHaveAccessibleDescription("1 key created")
    expect(screen.getByText("0 of 1 saved")).toBeInTheDocument()
    expect(await screen.findByText("Test call passed")).toBeInTheDocument()
    // One key: Copy all would say the same as the key's own copy.
    expect(
      screen.queryByRole("button", { name: /Copy all/ }),
    ).not.toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: /Download \.env/ }),
    ).toBeInTheDocument()

    const examples = screen.getByRole("button", { name: /^Code examples/ })
    expect(examples).toHaveAttribute("aria-expanded", "false")
    await user.click(examples)
    expect(screen.getByText(/Model names stay the same:/)).toBeVisible()
    expect(screen.getByLabelText("Base URL")).toHaveValue(
      "http://localhost:3000/api/v1",
    )
    expect(
      screen.getByText(/Keep your old key until the app works on Otari\./),
    ).toBeVisible()
  })

  it("says how to get a first call when the keys reach no model", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch")
    await done(importResult({ test: NO_MODEL }))
    expect(screen.getByText("Connect a provider to test.")).toBeInTheDocument()
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it("explains an unpriced model instead of sending a call it would refuse", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch")
    await done(
      importResult({
        test: {
          ...NO_MODEL,
          model: "openai/gpt-4o-mini",
          pricing_required: true,
        },
      }),
    )
    expect(screen.getByText(/openai\/gpt-4o-mini/)).toBeInTheDocument()
    expect(
      screen.getByRole("link", { name: "Set model prices" }),
    ).toHaveAttribute("href", "/organization/provider-keys")
    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it("ticks only what the apply did, and opens Finish moving on what failed", async () => {
    await done(
      importResult({
        test: NO_MODEL,
        results: [
          {
            item_id: "provider_key:openai",
            kind: "provider_key",
            outcome: "failed",
            message: "OpenAI refused the key.",
          },
        ],
      }),
    )
    // One line for the whole apply, its steps inside, and what failed in it.
    expect(
      screen.getByRole("button", {
        name: /^Created 1 key.*\. 1 provider key failed\.$/,
      }),
    ).toHaveAttribute("aria-expanded", "false")
    expect(
      screen.getByRole("button", { name: /^Finish moving/ }),
    ).toHaveAttribute("aria-expanded", "true")
    expect(screen.getByText("OpenAI refused the key.")).toBeVisible()
  })

  it("says which provider key failed on its own row, in plain words", async () => {
    mockImportApi({
      plan: () => managementPlan(),
      apply: async () =>
        importResult({
          test: NO_MODEL,
          results: [
            {
              item_id: "provider_key:openai",
              kind: "provider_key",
              outcome: "failed",
              message:
                "The connection test failed: Error code: 401 - {'type': 'error', 'request_id': 'req_011'}",
            },
          ],
          remaining: [
            {
              item_id: "provider_key:openai",
              kind: "provider_key",
              reason: "failed",
              title: "openai",
            },
          ],
        }),
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user, MANAGEMENT_TOKEN)
    await user.click(screen.getByRole("button", { name: CREATE }))
    const row = (
      await screen.findByRole("link", { name: /^Add OpenAI ••••3f9a again/ })
    ).closest("li")
    expect(row).toHaveTextContent(
      "OpenAI ••••3f9a didn't accept the key. Check it and add it again.",
    )
    expect(screen.queryByText(/Error code|request_id/)).toBeNull()
  })

  it("leads with what happened when no key was created, and takes focus there", async () => {
    mockImportApi({
      apply: async () =>
        importResult({
          created_keys: [],
          test: NO_MODEL,
        }),
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    const lead = await screen.findByRole("heading", {
      name: /^Connected OpenRouter for requests/,
    })
    await vi.waitFor(() => expect(lead).toHaveFocus())
    // Nothing to save, so nothing holds the way out.
    await user.click(screen.getByRole("button", { name: "Done" }))
    await vi.waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: DIALOG_TITLE }),
      ).not.toBeInTheDocument(),
    )
  })

  it("names each provider key left to add, and the management key to revoke", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      completionResponse(undefined, { provider: "openai" }),
    )
    mockImportApi({
      plan: () => managementPlan(),
      apply: async () =>
        importResult({
          remaining: [
            {
              item_id: "provider_key:openai",
              kind: "provider_key",
              reason: "secret_not_provided",
              title: "openai",
            },
          ],
        }),
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user, MANAGEMENT_TOKEN)
    await user.click(screen.getByRole("button", { name: CREATE }))
    const finish = await screen.findByRole("button", { name: /^Finish moving/ })
    await user.click(finish)
    expect(
      screen.getByRole("link", { name: /^Add OpenAI ••••3f9a/ }),
    ).toHaveAttribute("href", "/organization/provider-keys")
    expect(
      screen.getByText(/You can revoke management key ••••77aa at OpenRouter/),
    ).toBeInTheDocument()
  })

  it("continues first-run setup when the import started there", async () => {
    holdFirstRun(importPlan().workspace_id)
    const user = await done(importResult({ test: NO_MODEL }), {
      url: FIRST_RUN_URL,
    })
    expect(
      screen.queryByRole("button", { name: "Open Activity" }),
    ).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Continue setup" }))
    await user.click(screen.getByRole("button", { name: "Leave anyway" }))
    expect(await screen.findByTestId("location")).toHaveTextContent("/")
    // First run may open again over Activity, at the step it was left.
    expect(isFirstRunHeld(importPlan().workspace_id)).toBe(false)
  })

  it("keeps first run's place on every way out but its own", async () => {
    const workspaceId = importPlan().workspace_id
    rememberResumeStep(workspaceId, "keys")
    const user = await done(importResult({ test: NO_MODEL }), {
      url: FIRST_RUN_URL,
    })
    await user.click(screen.getByRole("button", { name: "Copy prod-backend" }))
    await user.click(screen.getByRole("button", { name: "Close" }))
    await vi.waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: DIALOG_TITLE }),
      ).not.toBeInTheDocument(),
    )
    expect(readResumeStep(workspaceId)).toBe("keys")
    expect(isFirstRunHeld(workspaceId)).toBe(false)
  })

  it("counts a passed test call as the first request, and keeps first run away", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(completionResponse())
    const invalidate = vi.spyOn(QueryClient.prototype, "invalidateQueries")
    const user = await done(importResult(), { url: FIRST_RUN_URL })
    expect(await screen.findByText("Test call passed")).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Continue setup" }),
    ).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Copy prod-backend" }))
    await user.click(screen.getByRole("button", { name: "Open Activity" }))
    expect(await screen.findByTestId("location")).toHaveTextContent("/")
    expect(isFirstRunHeld(importPlan().workspace_id)).toBe(true)
    // What first run decides on is read again before Activity opens, even
    // with no page reading it, so the gate sees the request.
    expect(invalidate).toHaveBeenCalledWith(
      expect.objectContaining({ refetchType: "all" }),
    )
  })
})
