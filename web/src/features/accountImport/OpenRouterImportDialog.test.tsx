import { screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import * as apiClient from "@/shared/api/client"
import {
  completionResponse,
  importPlan,
  importResult,
  keyItem,
  REGULAR_TOKEN,
} from "@/tests/accountImport"
import {
  CREATE,
  IMPORT_ROOT,
  mockImportApi,
  renderImportHub,
  toReview,
} from "@/tests/importDialog"
import { DIALOG_TITLE } from "./OpenRouterImportDialog"
import { KEY_FIELD_LABEL, PREVIEW_LABEL } from "./useConnectStep"

function dialog() {
  return screen.getByRole("dialog", { name: DIALOG_TITLE })
}

beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
})
afterEach(() => {
  vi.restoreAllMocks()
  sessionStorage.clear()
})

describe("OpenRouterImportDialog", () => {
  it("connects, reviews and finishes in one frame with a fixed title", async () => {
    const calls = mockImportApi()
    vi.spyOn(globalThis, "fetch").mockResolvedValue(completionResponse())
    const user = userEvent.setup()
    await renderImportHub()

    expect(
      await screen.findByRole("dialog", { name: DIALOG_TITLE }),
    ).toHaveAccessibleDescription("Step 1 of 3 · Connect")
    expect(screen.getByText("Read-only. Nothing is created yet.")).toBeVisible()
    await user.type(screen.getByLabelText(KEY_FIELD_LABEL), REGULAR_TOKEN)
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))

    // Review replaces Connect in the same frame and takes focus to its headline.
    const headline = await screen.findByRole("heading", {
      name: "Create 1 key and 1 spend limit in Default workspace.",
    })
    expect(dialog()).toHaveAccessibleDescription("Step 2 of 3 · Review")
    await vi.waitFor(() => expect(headline).toHaveFocus())
    expect(
      screen.getByText("Found 1 key and its $50/month limit."),
    ).toBeInTheDocument()
    expect(
      screen.getByText("Creates 1 key · 1 limit · OpenRouter route"),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText(KEY_FIELD_LABEL)).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Create 1 key" }))

    // Done: the result is the description, and the keys wait to be saved.
    await vi.waitFor(() =>
      expect(dialog()).toHaveAccessibleDescription("1 key created"),
    )
    expect(
      screen.getByRole("heading", { name: "Save your keys" }),
    ).toHaveFocus()
    expect(await screen.findByText("Test call passed")).toBeInTheDocument()
    expect(screen.getByText("Created 1 key")).toBeInTheDocument()
    expect(
      calls.find((call) => call.path === `${IMPORT_ROOT}/apply`)?.body,
    ).toMatchObject({
      plan_id: importPlan().plan_id,
      selected_item_ids: ["key:prod-backend", "budget:prod-backend"],
    })
  })

  it("keeps the pasted key when going back from Review", async () => {
    mockImportApi()
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: "Back" }))
    expect(dialog()).toHaveAccessibleDescription("Step 1 of 3 · Connect")
    expect(screen.getByLabelText(KEY_FIELD_LABEL)).toHaveValue(REGULAR_TOKEN)
    await vi.waitFor(() =>
      expect(screen.getByLabelText(KEY_FIELD_LABEL)).toHaveFocus(),
    )
  })

  it("closes untouched, and asks before discarding a touched review", async () => {
    mockImportApi()
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(
      screen.getByRole("radio", { name: "Don't connect OpenRouter" }),
    )
    await user.click(screen.getByRole("button", { name: "Close" }))
    expect(
      screen.getByText("Discard this import? Nothing was created."),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Keep reviewing" }))
    expect(
      screen.getByRole("radio", { name: "Don't connect OpenRouter" }),
    ).toBeChecked()
    await user.click(screen.getByRole("button", { name: "Close" }))
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await vi.waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: DIALOG_TITLE }),
      ).not.toBeInTheDocument(),
    )
    // The hub stays, and the dialog's secrets went with it.
    expect(
      screen.getByRole("button", { name: "Import from OpenRouter" }),
    ).toBeInTheDocument()
  })

  it("can't be dismissed while the apply runs, and asks in its footer before the page is left", async () => {
    let answer: (value: unknown) => void = () => {}
    mockImportApi({
      apply: () =>
        new Promise((resolve) => {
          answer = resolve
        }),
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    expect(
      await screen.findByText("Creating what you chose…"),
    ).toBeInTheDocument()
    expect(screen.getByText("Creating 1 key")).toBeInTheDocument()
    // The busy primary says what it is waiting on, not what it will do next.
    expect(
      screen.getByRole("button", { name: "Creating…" }),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Close" }),
    ).not.toBeInTheDocument()
    await user.keyboard("{Escape}")
    expect(dialog()).toBeInTheDocument()

    // The sidebar sits under the dialog, as the browser's back button does.
    await user.click(screen.getByRole("link", { name: "Keys", hidden: true }))
    expect(await within(dialog()).findByRole("alert")).toHaveTextContent(
      "Leave without saving your keys? Otari can't show them again.",
    )
    // Asked in the frame, never by a dialog over it.
    expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument()
    const stay = screen.getByRole("button", { name: "Stay and save keys" })
    await vi.waitFor(() => expect(stay).toHaveFocus())
    await user.click(stay)
    answer(importResult({ test: { ...importResult().test, model: null } }))
    await vi.waitFor(() =>
      expect(dialog()).toHaveAccessibleDescription("1 key created"),
    )
    expect(screen.queryByTestId("location")).not.toBeInTheDocument()
  })

  it("holds the browser's own Back on Done, with the address on the dialog", async () => {
    // The browser's history, which a Back moves before anything can ask.
    window.history.replaceState(null, "", "/organization")
    window.history.pushState(null, "", "/import?source=openrouter")
    mockImportApi()
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    await screen.findByRole("heading", { name: "Save your keys" })

    window.history.back()
    expect(
      await within(dialog()).findByText(
        "Leave without saving your keys? Otari can't show them again.",
      ),
    ).toHaveAttribute("role", "alert")
    expect(`${window.location.pathname}${window.location.search}`).toBe(
      "/import?source=openrouter",
    )

    // Leaving goes where the Back was going.
    await user.click(screen.getByRole("button", { name: "Leave anyway" }))
    await vi.waitFor(() =>
      expect(window.location.pathname).toBe("/organization"),
    )
  })

  it("asks before the browser's back drops a touched review", async () => {
    mockImportApi()
    const user = userEvent.setup()
    await renderImportHub({ history: ["/import"] })
    await toReview(user)
    await user.click(
      screen.getByRole("radio", { name: "Don't connect OpenRouter" }),
    )
    await user.click(
      screen.getByRole("button", { name: "Browser back", hidden: true }),
    )
    expect(await within(dialog()).findByRole("alert")).toHaveTextContent(
      "Discard this import? Nothing was created.",
    )
    await vi.waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Keep reviewing" }),
      ).toHaveFocus(),
    )
    await user.click(screen.getByRole("button", { name: "Discard" }))
    await vi.waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: DIALOG_TITLE }),
      ).not.toBeInTheDocument(),
    )
  })

  it("never promises nothing was created after an apply that may have run", async () => {
    mockImportApi({
      apply: async () => {
        throw new apiClient.ApiError(504, "Gateway Timeout")
      },
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    await screen.findByText("The import may have finished.")
    expect(screen.queryByText(/Nothing was read or changed/)).toBeNull()
    expect(screen.getByRole("button", { name: "Scan again" })).toBeEnabled()
    await user.click(
      screen.getByRole("radio", { name: "Don't connect OpenRouter" }),
    )
    await user.click(screen.getByRole("button", { name: "Close" }))
    expect(screen.getByText("Discard this import?")).toBeInTheDocument()
    expect(screen.queryByText(/Nothing was created/)).not.toBeInTheDocument()
  })

  it("returns to the review with its choices and its refusal in focus when the apply is refused", async () => {
    mockImportApi({
      apply: async () => {
        throw new apiClient.ApiError(400, "No.", "import_selection_invalid")
      },
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    expect(
      await screen.findByText(
        "Some of what you selected can't be imported that way.",
      ),
    ).toBeInTheDocument()
    expect(dialog()).toHaveAccessibleDescription("Step 2 of 3 · Review")
    expect(screen.getByRole("button", { name: CREATE })).toBeInTheDocument()
    await vi.waitFor(() => expect(screen.getByRole("alert")).toHaveFocus())
  })

  it("turns the primary into Scan again for an expired review, then starts clean", async () => {
    mockImportApi({
      apply: async () => {
        throw new apiClient.ApiError(404, "gone", "import_plan_not_found")
      },
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    expect(
      await screen.findByText("This review is out of date."),
    ).toBeInTheDocument()
    // The notice and the primary say it; the footer adds nothing.
    expect(screen.queryByText("Scan again to continue.")).toBeNull()
    await user.click(screen.getByRole("button", { name: "Scan again" }))
    // The refusal was about the old plan, so it goes with it.
    await vi.waitFor(() =>
      expect(screen.queryByRole("alert")).not.toBeInTheDocument(),
    )
    expect(screen.getByRole("button", { name: CREATE })).toBeEnabled()
  })

  it("shows a placeholder, not a key field, until it knows who is asking", async () => {
    mockImportApi({ contextPending: true })
    await renderImportHub()
    await screen.findByRole("dialog", { name: DIALOG_TITLE })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(screen.queryByLabelText(KEY_FIELD_LABEL)).not.toBeInTheDocument()
    expect(
      screen.queryByText(/^Only an owner or admin/),
    ).not.toBeInTheDocument()
  })

  it("offers to read the organization again when it could not, then asks for the key", async () => {
    mockImportApi({ contextFailures: 1 })
    const user = userEvent.setup()
    await renderImportHub()
    expect(
      await screen.findByText(/^Otari couldn't load your organization/),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText(KEY_FIELD_LABEL)).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Try again" }))
    expect(await screen.findByLabelText(KEY_FIELD_LABEL)).toBeInTheDocument()
  })

  it("says so to someone in no organization, instead of waiting forever", async () => {
    mockImportApi({ noOrganization: true })
    await renderImportHub()
    expect(
      await screen.findByText(/^You aren't in an Otari organization yet/),
    ).toBeInTheDocument()
    expect(screen.queryByLabelText(KEY_FIELD_LABEL)).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Try again" }),
    ).not.toBeInTheDocument()
  })

  it("tells someone who cannot import who can, instead of asking for a key", async () => {
    mockImportApi({ role: "member" })
    await renderImportHub()
    expect(
      await screen.findByText(
        /^Only an owner or admin of this Otari organization can import\./,
      ),
    ).toBeInTheDocument()
    expect(screen.getByLabelText("Link to this import")).toHaveValue(
      `${window.location.origin}/import?source=openrouter`,
    )
    expect(screen.queryByLabelText(KEY_FIELD_LABEL)).not.toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: PREVIEW_LABEL }),
    ).not.toBeInTheDocument()
    // A dead end promises no steps, and has a way out besides the corner.
    expect(dialog()).not.toHaveAccessibleDescription(/^Step/)
    const closes = screen.getAllByRole("button", { name: "Close" })
    expect(closes).toHaveLength(2)
    await userEvent.setup().click(closes[1] as HTMLElement)
    await vi.waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: DIALOG_TITLE }),
      ).not.toBeInTheDocument(),
    )
  })

  it("holds the way out of Done until every key is saved, and lets go once they are", async () => {
    mockImportApi()
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      completionResponse({
        model: "x",
        choices: [{ message: { role: "assistant", content: "ok" } }],
      }),
    )
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    await screen.findByRole("heading", { name: "Save your keys" })

    await user.click(screen.getByRole("button", { name: "Done" }))
    expect(within(dialog()).getByRole("alert")).toHaveTextContent(
      "Leave without saving your keys? Otari can't show them again.",
    )
    await vi.waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Stay and save keys" }),
      ).toHaveFocus(),
    )
    await user.click(screen.getByRole("button", { name: "Stay and save keys" }))
    await vi.waitFor(() =>
      expect(
        screen.getByRole("heading", { name: "Save your keys" }),
      ).toHaveFocus(),
    )

    // Asked again, then answered by saving: the question goes on its own.
    await user.click(screen.getByRole("button", { name: "Done" }))
    await user.click(screen.getByRole("button", { name: "Copy prod-backend" }))
    expect(await screen.findByText("1 of 1 saved")).toBeInTheDocument()
    expect(
      screen.queryByText(/^Leave without saving your keys/),
    ).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Done" }))
    await vi.waitFor(() =>
      expect(
        screen.queryByRole("dialog", { name: DIALOG_TITLE }),
      ).not.toBeInTheDocument(),
    )
  })

  it("leaves for API keys anyway when asked, without asking twice", async () => {
    mockImportApi()
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    await screen.findByRole("heading", { name: "Save your keys" })
    await user.click(screen.getByRole("button", { name: "View API keys" }))
    await user.click(screen.getByRole("button", { name: "Leave anyway" }))
    expect(await screen.findByTestId("location")).toHaveTextContent("/keys")
  })

  it("asks before Review's View API keys drops a touched review", async () => {
    mockImportApi({
      plan: () =>
        importPlan({
          items: [
            keyItem("prod-backend", {
              already_imported: true,
              selectable: false,
              default_selected: false,
            }),
          ],
        }),
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(
      screen.getByRole("radio", { name: "Don't connect OpenRouter" }),
    )
    await user.click(screen.getByRole("button", { name: "View API keys" }))
    expect(
      screen.getByText("Discard this import? Nothing was created."),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Discard" }))
    expect(await screen.findByTestId("location")).toHaveTextContent("/keys")
  })

  it("ignores a rescan that answers after Back", async () => {
    let answer: (plan: unknown) => void = () => {}
    let scans = 0
    mockImportApi({
      plan: () => {
        scans += 1
        return (
          scans === 2
            ? new Promise((resolve) => {
                answer = resolve
              })
            : importPlan({ plan_id: `plan_${scans}` })
        ) as never
      },
      apply: async () => {
        throw new apiClient.ApiError(404, "gone", "import_plan_not_found")
      },
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    await user.click(await screen.findByRole("button", { name: "Scan again" }))
    expect(
      screen.getByRole("button", { name: "Scanning…" }),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Back" }))
    expect(dialog()).toHaveAccessibleDescription("Step 1 of 3 · Connect")
    answer(importPlan({ plan_id: "late" }))
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(dialog()).toHaveAccessibleDescription("Step 1 of 3 · Connect")

    // A fresh preview starts clean: the old plan's refusal stays with it.
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))
    await screen.findByText(/^Step 2 of 3/)
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(screen.getByRole("button", { name: CREATE })).toBeEnabled()
  })

  it("marks a partial apply, with the keys to save still first", async () => {
    mockImportApi({
      apply: async () =>
        importResult({
          test: { ...importResult().test, model: null },
          results: [
            {
              item_id: "provider_key:openai",
              kind: "provider_key",
              outcome: "failed",
              message: "OpenAI refused the key.",
            },
          ],
        }),
    })
    const user = userEvent.setup()
    await renderImportHub()
    await toReview(user)
    await user.click(screen.getByRole("button", { name: CREATE }))
    const lead = await screen.findByRole("heading", { name: "Save your keys" })
    await vi.waitFor(() => expect(lead).toHaveFocus())
    // Finish moving opens on its own, with what failed and why.
    expect(within(dialog()).getByText("OpenAI refused the key.")).toBeVisible()
  })
})
