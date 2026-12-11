import { screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { CreatedImportedKey } from "@/client"
import { CONCEALED_SECRET } from "@/design-system/actions/CopyField"
import { createdKey } from "@/tests/accountImport"
import { renderWithRouter } from "@/tests/router"
import { maskedTail } from "./planFormat"
import { ReplacementKeys, useKeySaves } from "./ReplacementKeys"

const BASE = "https://gw.example/api/v1"
const KEYS = [
  createdKey(),
  createdKey({
    item_id: "key:eval",
    key_id: "66666666-6666-6666-6666-666666666666",
    name: "eval",
    secret: "tk-secret-eval",
    replaces_label: null,
  }),
]

function Harness({ keys }: { keys: readonly CreatedImportedKey[] }) {
  const saves = useKeySaves(keys)
  return (
    <ReplacementKeys
      keys={keys}
      baseUrl={BASE}
      primaryItemId="key:prod-backend"
      saves={saves}
    />
  )
}

function renderKeys(keys: readonly CreatedImportedKey[] = KEYS) {
  return renderWithRouter(<Harness keys={keys} />)
}

beforeEach(() => {
  vi.clearAllMocks()
})
afterEach(() => {
  vi.restoreAllMocks()
})

describe("ReplacementKeys", () => {
  it("hands each secret over concealed, with what it replaces", async () => {
    const user = userEvent.setup()
    await renderKeys()
    expect(
      screen.getByRole("heading", { name: "Save your keys" }),
    ).toBeInTheDocument()
    expect(screen.getByText("Otari shows them once.")).toBeVisible()
    expect(
      screen.getByText(`replaces ${maskedTail("sk-or-v1-a1…a1b2")}`),
    ).toBeInTheDocument()
    const field = screen.getByLabelText("prod-backend")
    expect(field).toHaveValue(CONCEALED_SECRET)
    await user.click(screen.getByRole("button", { name: "Show prod-backend" }))
    expect(field).toHaveValue("tk-secret-prod-backend")
    // Rotating a secret made seconds ago is not offered here.
    expect(screen.queryByRole("link", { name: /Rotate/ })).toBeNull()
  })

  it("shows a fingerprint when the server sent one", async () => {
    await renderKeys([
      {
        ...createdKey(),
        key_prefix: "tk-abc1234",
        key_suffix: "wxyz",
      } as CreatedImportedKey,
    ])
    expect(screen.getByLabelText("prod-backend")).toHaveValue(
      "tk-abc1234••••••••wxyz",
    )
  })

  it("counts the secrets saved, one at a time", async () => {
    const user = userEvent.setup()
    await renderKeys()
    expect(screen.getByText("0 of 2 saved")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Copy prod-backend" }))
    expect(await screen.findByText("1 of 2 saved")).toBeInTheDocument()
    expect(await navigator.clipboard.readText()).toBe("tk-secret-prod-backend")
    await user.click(screen.getByRole("button", { name: "Copy eval" }))
    expect(await screen.findByText("2 of 2 saved")).toBeInTheDocument()
  })

  it("copies every key at once as .env text, with no second accent", async () => {
    const user = userEvent.setup()
    await renderKeys()
    // The dialog's footer holds the one primary.
    expect(
      screen.getByRole("button", { name: "Download .env" }),
    ).not.toHaveClass("button--primary")
    expect(
      screen.getByText("The .env file holds secrets. Keep it out of git."),
    ).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Copy all" }))
    expect(await navigator.clipboard.readText()).toBe(
      [
        "# Otari keys, created by the OpenRouter import. Plaintext secrets: keep this file out of git.",
        `OTARI_BASE_URL=${BASE}`,
        "# The key your app reads: prod-backend.",
        "OTARI_API_KEY=tk-secret-prod-backend",
        "OTARI_KEY_PROD_BACKEND=tk-secret-prod-backend",
        "OTARI_KEY_EVAL=tk-secret-eval",
        "",
      ].join("\n"),
    )
    expect(screen.getByRole("button", { name: "Copied" })).toBeInTheDocument()
    expect(screen.getByText("2 of 2 saved")).toBeInTheDocument()
  })

  it("offers no Copy all for a single key, whose own copy is enough", async () => {
    const user = userEvent.setup()
    await renderKeys([createdKey()])
    expect(
      screen.queryByRole("button", { name: "Copy all" }),
    ).not.toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Copy prod-backend" }))
    expect(await navigator.clipboard.readText()).toBe("tk-secret-prod-backend")
    expect(await screen.findByText("1 of 1 saved")).toBeInTheDocument()
  })

  it("counts a download as saving every key", async () => {
    const click = vi
      .spyOn(HTMLAnchorElement.prototype, "click")
      .mockImplementation(() => {})
    const user = userEvent.setup()
    await renderKeys()
    await user.click(screen.getByRole("button", { name: "Download .env" }))
    expect(click).toHaveBeenCalledTimes(1)
    expect(
      screen.getByRole("button", { name: "Downloaded" }),
    ).toBeInTheDocument()
    expect(screen.getByText("2 of 2 saved")).toBeInTheDocument()
  })
})
