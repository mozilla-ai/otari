import { screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"
import { REGULAR_TOKEN } from "@/tests/accountImport"
import { mockImportApi, renderImportHub } from "@/tests/importDialog"
import { DIALOG_TITLE } from "./OpenRouterImportDialog"
import { KEY_FIELD_LABEL } from "./useConnectStep"

afterEach(() => {
  vi.restoreAllMocks()
})

describe("ImportHubPage", () => {
  it("lists each source as a row with its own Import button", async () => {
    mockImportApi()
    await renderImportHub({ url: "/import" })
    expect(screen.getByRole("heading", { name: "Import" })).toBeInTheDocument()
    expect(
      screen.getByText(
        /Bring your keys and limits from another gateway\. Nothing is created until you confirm\./,
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText("API keys, spend limits and provider keys"),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Import from OpenRouter" }),
    ).toHaveTextContent("Import")
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument()
  })

  it("opens the dialog in the URL, and closing it clears the key and returns focus", async () => {
    mockImportApi()
    const user = userEvent.setup()
    await renderImportHub({ url: "/import" })
    const trigger = screen.getByRole("button", {
      name: "Import from OpenRouter",
    })
    await user.click(trigger)
    expect(
      await screen.findByRole("dialog", { name: DIALOG_TITLE }),
    ).toBeInTheDocument()
    expect(screen.getByTestId("search")).toHaveTextContent("?source=openrouter")
    await user.type(
      await screen.findByLabelText(KEY_FIELD_LABEL),
      REGULAR_TOKEN,
    )

    await user.click(screen.getByRole("button", { name: "Cancel" }))
    await vi.waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    )
    expect(screen.getByTestId("search")).toBeEmptyDOMElement()
    await vi.waitFor(() => expect(trigger).toHaveFocus())

    // A fresh opening starts empty: the secret left with the dialog.
    await user.click(trigger)
    expect(await screen.findByLabelText(KEY_FIELD_LABEL)).toHaveValue("")
  })

  it("opens straight into the dialog from a link that names the source", async () => {
    mockImportApi()
    await renderImportHub({ url: "/import?source=openrouter&from=first-run" })
    expect(
      await screen.findByRole("dialog", { name: DIALOG_TITLE }),
    ).toHaveAccessibleDescription("Step 1 of 3 · Connect")
  })
})
