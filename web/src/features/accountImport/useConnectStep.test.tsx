import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import type { ImportPlan } from "@/client"
import * as apiClient from "@/shared/api/client"
import { importPlan, REGULAR_TOKEN, WORKSPACE_ID } from "@/tests/accountImport"
import { renderWithRouter } from "@/tests/router"
import {
  KEY_FIELD_LABEL,
  KEY_HELP,
  PREVIEW_LABEL,
  RATE_LIMIT_RETRY_SECONDS,
  TRUST_LINE,
  useConnectStep,
} from "./useConnectStep"

/** The step's slots laid out flat, as the dialog's frame would hold them. */
function Harness({
  workspaceId,
  onPlanned,
}: {
  workspaceId: string
  onPlanned: (plan: ImportPlan, token: string) => void
}) {
  const face = useConnectStep({
    workspaceId,
    role: "manager",
    onRetryRole: () => {},
    isRetryingRole: false,
    onPlanned,
    onCancel: () => {},
  })
  return (
    <div data-scanning={face.isScanning ? "true" : "false"}>
      {face.body}
      <div>{face.status}</div>
      {face.footerStart}
      {face.actions}
    </div>
  )
}

function renderStage({ workspaceId = WORKSPACE_ID } = {}) {
  const onPlanned = vi.fn()
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  })
  const view = render(
    <QueryClientProvider client={client}>
      <Harness workspaceId={workspaceId} onPlanned={onPlanned} />
    </QueryClientProvider>,
  )
  return Object.assign(onPlanned, { container: view.container })
}

beforeEach(() => {
  vi.clearAllMocks()
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe("useConnectStep", () => {
  it("reads the pasted key into the selected workspace and hands the plan on", async () => {
    const plan = importPlan()
    const spy = vi.spyOn(apiClient, "apiFetch").mockResolvedValue(plan as never)
    const user = userEvent.setup()
    const onPlanned = renderStage()

    expect(screen.getByText(TRUST_LINE)).toBeInTheDocument()
    expect(screen.getByText(KEY_HELP)).toBeInTheDocument()
    await user.type(screen.getByLabelText(KEY_FIELD_LABEL), REGULAR_TOKEN)
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))

    await vi.waitFor(() =>
      expect(onPlanned).toHaveBeenCalledWith(plan, REGULAR_TOKEN),
    )
    expect(spy).toHaveBeenCalledWith(
      "/organizations/me/imports/openrouter/plan",
      {
        method: "POST",
        body: JSON.stringify({
          token: REGULAR_TOKEN,
          workspace_id: WORKSPACE_ID,
        }),
        signal: expect.any(AbortSignal),
      },
    )
  })

  it("reads the key on Enter", async () => {
    vi.spyOn(apiClient, "apiFetch").mockResolvedValue(importPlan() as never)
    const user = userEvent.setup()
    const onPlanned = renderStage()
    await user.type(
      screen.getByLabelText(KEY_FIELD_LABEL),
      `${REGULAR_TOKEN}{Enter}`,
    )
    await vi.waitFor(() => expect(onPlanned).toHaveBeenCalled())
  })

  it("clears a refusal once the key is edited", async () => {
    vi.spyOn(apiClient, "apiFetch").mockRejectedValue(
      new apiClient.ApiError(400, "rejected", "import_source_key_rejected"),
    )
    const user = userEvent.setup()
    renderStage()
    const field = screen.getByLabelText(KEY_FIELD_LABEL)
    await user.type(field, `${REGULAR_TOKEN}{Enter}`)
    expect(
      await screen.findByText(/^OpenRouter didn't recognize this key\./),
    ).toBeInTheDocument()
    await user.type(field, "x")
    expect(
      screen.queryByText(/^OpenRouter didn't recognize this key\./),
    ).not.toBeInTheDocument()
  })

  it("retries a rate-limited scan at once when asked", async () => {
    const plan = importPlan()
    const spy = vi
      .spyOn(apiClient, "apiFetch")
      .mockRejectedValueOnce(
        new apiClient.ApiError(429, "slow down", "import_source_rate_limited"),
      )
      .mockResolvedValueOnce(plan as never)
    const user = userEvent.setup()
    const onPlanned = renderStage()
    await user.type(
      screen.getByLabelText(KEY_FIELD_LABEL),
      `${REGULAR_TOKEN}{Enter}`,
    )
    await user.click(await screen.findByRole("button", { name: "Retry now" }))
    await vi.waitFor(() =>
      expect(onPlanned).toHaveBeenCalledWith(plan, REGULAR_TOKEN),
    )
    expect(spy).toHaveBeenCalledTimes(2)
  })

  it("asks for a key before reading anything", async () => {
    const spy = vi.spyOn(apiClient, "apiFetch")
    const user = userEvent.setup()
    renderStage()
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))
    expect(await screen.findByText("Paste a key first.")).toBeInTheDocument()
    expect(spy).not.toHaveBeenCalled()
  })

  it("says under the field when OpenRouter does not recognize the key", async () => {
    vi.spyOn(apiClient, "apiFetch").mockRejectedValue(
      new apiClient.ApiError(400, "rejected", "import_source_key_rejected"),
    )
    const user = userEvent.setup()
    const onPlanned = renderStage()
    await user.type(screen.getByLabelText(KEY_FIELD_LABEL), REGULAR_TOKEN)
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))
    expect(
      await screen.findByText(/^OpenRouter didn't recognize this key\./),
    ).toBeInTheDocument()
    expect(screen.getByLabelText(KEY_FIELD_LABEL)).toHaveAttribute(
      "aria-invalid",
      "true",
    )
    // The field says it, and announces it, so no banner repeats it.
    expect(screen.getByRole("alert")).toHaveTextContent(
      /^OpenRouter didn't recognize this key\./,
    )
    expect(onPlanned).not.toHaveBeenCalled()
  })

  it("reads the same key again when Preview is pressed after a refusal", async () => {
    const spy = vi
      .spyOn(apiClient, "apiFetch")
      .mockRejectedValueOnce(
        new apiClient.ApiError(400, "No.", "import_source_key_rejected"),
      )
      .mockResolvedValueOnce(importPlan() as never)
    const user = userEvent.setup()
    const onPlanned = renderStage()
    await user.type(screen.getByLabelText(KEY_FIELD_LABEL), REGULAR_TOKEN)
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))
    expect(
      await screen.findByText(/OpenRouter didn't recognize this key\./),
    ).toBeInTheDocument()
    // The field is marked invalid, and that must not swallow the next press.
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))
    await vi.waitFor(() => expect(onPlanned).toHaveBeenCalled())
    expect(spy).toHaveBeenCalledTimes(2)
  })

  it("keeps the button in place and named while it reads, and sweeps the frame", async () => {
    let answer: (value: unknown) => void = () => {}
    vi.spyOn(apiClient, "apiFetch").mockImplementation(
      () =>
        new Promise((resolve) => {
          answer = resolve
        }) as never,
    )
    const user = userEvent.setup()
    const onPlanned = renderStage()
    await user.type(screen.getByLabelText(KEY_FIELD_LABEL), REGULAR_TOKEN)
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))

    expect(
      await screen.findByText("Reading your OpenRouter setup…"),
    ).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: PREVIEW_LABEL }),
    ).not.toBeDisabled()
    expect(onPlanned.container.firstElementChild).toHaveAttribute(
      "data-scanning",
      "true",
    )
    answer(importPlan())
    await vi.waitFor(() => expect(onPlanned).toHaveBeenCalled())
  })

  it("says what to do once the retry is rate-limited too", async () => {
    vi.spyOn(apiClient, "apiFetch").mockRejectedValue(
      new apiClient.ApiError(429, "slow down", "import_source_rate_limited"),
    )
    const user = userEvent.setup()
    renderStage()
    await user.type(
      screen.getByLabelText(KEY_FIELD_LABEL),
      `${REGULAR_TOKEN}{Enter}`,
    )
    await user.click(await screen.findByRole("button", { name: "Retry now" }))
    expect(
      await screen.findByText("OpenRouter is busy and asked us to slow down."),
    ).toBeInTheDocument()
    expect(
      screen.getByText("Wait a minute, then try again."),
    ).toBeInTheDocument()
  })

  it("says what each kind of key imports, and where to make a management key", () => {
    renderStage()
    expect(screen.getByText(KEY_HELP)).toBeInTheDocument()
    expect(
      screen.getByRole("link", { name: "Create a read-only management key" }),
    ).toHaveAttribute("href", "https://openrouter.ai/settings/management-keys")
  })

  it("counts down a rate limit and retries once on its own", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const plan = importPlan()
    const spy = vi
      .spyOn(apiClient, "apiFetch")
      .mockRejectedValueOnce(
        new apiClient.ApiError(429, "slow down", "import_source_rate_limited"),
      )
      .mockResolvedValueOnce(plan as never)
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
    const onPlanned = renderStage()
    await user.type(screen.getByLabelText(KEY_FIELD_LABEL), REGULAR_TOKEN)
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))

    // The reason is announced once; the ticking count stays out of it.
    expect(await screen.findByRole("status")).toHaveTextContent(
      /^OpenRouter asked us to slow down\.$/,
    )
    expect(
      screen.getByText(`Retrying in ${RATE_LIMIT_RETRY_SECONDS}s…`),
    ).toBeInTheDocument()
    // One second per act: each tick is scheduled by the render the last one caused.
    for (let second = 0; second < RATE_LIMIT_RETRY_SECONDS; second += 1) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1_000)
      })
    }
    await vi.waitFor(() =>
      expect(onPlanned).toHaveBeenCalledWith(plan, REGULAR_TOKEN),
    )
    expect(spy).toHaveBeenCalledTimes(2)
  })

  it("holds a workspace-scoped key until the operator continues anyway", async () => {
    const plan = importPlan({
      token: {
        kind: "management",
        scope: "workspace",
        label: "sk-or-v1-55…55bb",
      },
    })
    vi.spyOn(apiClient, "apiFetch").mockResolvedValue(plan as never)
    const user = userEvent.setup()
    const onPlanned = renderStage()
    await user.type(
      screen.getByLabelText(KEY_FIELD_LABEL),
      "sk-or-v1-wsmgmt-demo-55bb",
    )
    await user.click(screen.getByRole("button", { name: PREVIEW_LABEL }))

    expect(
      await screen.findByText("This key reads one OpenRouter workspace."),
    ).toBeInTheDocument()
    // The primary becomes the warning's way on.
    expect(
      screen.queryByRole("button", { name: PREVIEW_LABEL }),
    ).not.toBeInTheDocument()
    expect(onPlanned).not.toHaveBeenCalled()
    await user.click(
      screen.getByRole("button", { name: "Preview this workspace" }),
    )
    expect(onPlanned).toHaveBeenCalledWith(plan, "sk-or-v1-wsmgmt-demo-55bb")
    // Accepted, the notice is spent: Back finds the key, not the question.
    expect(
      screen.queryByText("This key reads one OpenRouter workspace."),
    ).not.toBeInTheDocument()
  })

  it("lets Enter continue with a workspace-scoped key", async () => {
    const plan = importPlan({
      token: {
        kind: "management",
        scope: "workspace",
        label: "sk-or-v1-55…55bb",
      },
    })
    vi.spyOn(apiClient, "apiFetch").mockResolvedValue(plan as never)
    const user = userEvent.setup()
    const onPlanned = renderStage()
    await user.type(
      screen.getByLabelText(KEY_FIELD_LABEL),
      "sk-or-v1-wsmgmt-demo-55bb{Enter}",
    )
    await screen.findByText("This key reads one OpenRouter workspace.")
    await user.type(screen.getByLabelText(KEY_FIELD_LABEL), "{Enter}")
    expect(onPlanned).toHaveBeenCalledWith(plan, "sk-or-v1-wsmgmt-demo-55bb")
  })

  it("keeps the focus on the field while it reads, and through a refusal", async () => {
    let refuse: (error: unknown) => void = () => {}
    vi.spyOn(apiClient, "apiFetch").mockImplementation(
      () =>
        new Promise((_, reject) => {
          refuse = reject
        }) as never,
    )
    const user = userEvent.setup()
    renderStage()
    const field = screen.getByLabelText(KEY_FIELD_LABEL)
    await user.type(field, `${REGULAR_TOKEN}{Enter}`)

    await screen.findByText("Reading your OpenRouter setup…")
    expect(field).toHaveAttribute("readonly")
    expect(field).toHaveFocus()
    refuse(new apiClient.ApiError(502, "", undefined))
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Couldn't reach OpenRouter.",
    )
    expect(field).toHaveFocus()
  })

  it("sends a caller with no workspace to make one", async () => {
    const client = new QueryClient()
    await renderWithRouter(
      <QueryClientProvider client={client}>
        <Harness workspaceId="" onPlanned={() => {}} />
      </QueryClientProvider>,
    )
    expect(
      screen.getByRole("link", { name: "Create a workspace" }),
    ).toHaveAttribute("href", "/workspaces")
    expect(screen.getByRole("button", { name: PREVIEW_LABEL })).toBeDisabled()
  })
})
