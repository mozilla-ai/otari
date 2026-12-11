import {
  focusManager,
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query"
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import type {
  CatalogResponse,
  OrganizationContext,
  PlaygroundComparisons,
  PlaygroundConsent,
  PlaygroundConversations,
  PlaygroundFavoriteModels,
  PlaygroundFile,
  PlaygroundFiles,
  PlaygroundMessages,
  PlaygroundTools,
} from "@/client"
import { PlaygroundPage } from "@/features/playground/PlaygroundPage"
import * as apiClient from "@/shared/api/client"
import {
  SelectedWorkspaceProvider,
  useSelectedWorkspace,
} from "@/shared/hooks/SelectedWorkspace"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import {
  bootstrap,
  catalogModelSummary,
  catalogResponse,
  organizationContext,
} from "@/tests/fixtures"
import { withRouter } from "@/tests/router"

// The error-action seam, replaced the way a superset build's alias replaces it,
// so what a failed turn hands it is observable. It answers only a refusal that
// carries a code, so the failures elsewhere in this file render as the base does.
vi.mock("@/features/playground/overlayErrorAction", () => ({
  PlaygroundErrorAction: ({
    status,
    code,
  }: {
    status: number | null
    code: string | null
  }) => (code ? <p>{`action for ${status} ${code}`}</p> : null),
}))

/** Mirrors `RATING_ACKNOWLEDGEMENT_MS` in `hooks/usePlayground.ts`. */
const RATING_ACKNOWLEDGEMENT_MS = 3000

const WORKSPACE_ID = "44444444-4444-4444-4444-444444444444"

const CATALOG: CatalogResponse = catalogResponse([
  catalogModelSummary({
    id: "gpt-4o",
    vendor: "OpenAI",
    selector: "gpt-4o",
    selectors: ["openai:gpt-4o"],
  }),
  catalogModelSummary({
    id: "claude-sonnet-4",
    vendor: "Anthropic",
    selector: "claude-sonnet-4",
    selectors: ["anthropic:claude-sonnet-4"],
  }),
  // Not a chat model: it must not reach the picker.
  catalogModelSummary({
    id: "text-embedding-3-small",
    vendor: "OpenAI",
    selector: "text-embedding-3-small",
    selectors: ["openai:text-embedding-3-small"],
  }),
])

const NO_TOOLS: PlaygroundTools = {
  web_search: {
    configured: false,
    enabled: false,
    reason: "No backend is configured on this deployment.",
  },
  web_fetch: {
    configured: false,
    enabled: false,
    reason: "Web fetch is turned off on this deployment.",
  },
  code_execution: {
    configured: false,
    enabled: false,
    reason: "No backend is configured on this deployment.",
  },
  files: {
    configured: false,
    enabled: false,
    reason: "File uploads are turned off on this deployment.",
  },
  mcp_servers: [],
}

const FILES_ON: PlaygroundTools = {
  ...NO_TOOLS,
  files: { configured: true, enabled: true, reason: null },
}

function uploaded(file: File): PlaygroundFile {
  return {
    id: `file-${file.name}`,
    object: "file",
    bytes: file.size,
    created_at: 0,
    expires_at: null,
    filename: file.name,
    purpose: "user_data",
  }
}

function context(): OrganizationContext {
  return organizationContext({
    workspace_memberships: [
      { workspace_id: WORKSPACE_ID, name: "Default", role: "owner" },
    ],
  }) as OrganizationContext
}

const SECOND_WORKSPACE_ID = "55555555-5555-5555-5555-555555555555"

function twoWorkspaces(): OrganizationContext {
  return organizationContext({
    workspace_memberships: [
      { workspace_id: WORKSPACE_ID, name: "Default", role: "owner" },
      { workspace_id: SECOND_WORKSPACE_ID, name: "Second", role: "owner" },
    ],
  }) as OrganizationContext
}

/**
 * The switcher's own `select`, exposed as buttons.
 *
 * The real `SelectedWorkspaceProvider` and the real `select` the sidebar's
 * switcher calls, so this drives the actual code path rather than a stub of it;
 * what it skips is the switcher's popover, which belongs to the shell and has
 * its own tests.
 */
function WorkspacePicker() {
  const { memberships, select } = useSelectedWorkspace()
  return (
    <div>
      {memberships.map((membership) => (
        <button
          key={membership.workspace_id}
          type="button"
          onClick={() => select(membership.workspace_id)}
        >
          Select {membership.name}
        </button>
      ))}
    </div>
  )
}

interface ApiState {
  consent?: PlaygroundConsent
  conversations?: PlaygroundConversations
  comparisons?: PlaygroundComparisons
  favorites?: PlaygroundFavoriteModels
  catalog?: CatalogResponse
  messages?: PlaygroundMessages
  context?: OrganizationContext
  tools?: PlaygroundTools
  /** Answers one upload; a thrown error is the gateway refusing it. */
  upload?: (file: File) => PlaygroundFile
  /** One listing, or one per request so a test can page by `after`. */
  files?: PlaygroundFiles | ((path: string) => PlaygroundFiles)
  /** Whether the deployment can keep trace content, which offers prompt capture. */
  contentAvailable?: boolean
}

/**
 * The transport, and only the transport.
 *
 * Every hook, query key, derivation and formatter below it is the real one,
 * which is the point: mocking `usePlaygroundConsent` would hide a changed key
 * or an unrendered loading state, which are the regressions worth catching
 * here.
 */
function mockApi(state: ApiState = {}) {
  const writes: { url: string; method: string; body: unknown }[] = []
  const fetchSpy = vi
    .spyOn(apiClient, "apiFetch")
    .mockImplementation(async (path, init) => {
      const method = (init?.method ?? "GET").toUpperCase()
      if (method !== "GET") {
        writes.push({
          url: path,
          method,
          body:
            init?.body instanceof FormData
              ? init.body
              : init?.body
                ? JSON.parse(String(init.body))
                : undefined,
        })
      }
      if (path.startsWith("/playground/files") && method === "POST") {
        const form = init?.body as FormData
        const file = form.get("file") as File
        return (state.upload ?? uploaded)(file) as never
      }
      if (path.startsWith("/playground/files") && method === "DELETE") {
        return undefined as never
      }
      if (path.startsWith("/playground/files")) {
        if (typeof state.files === "function") {
          return state.files(path) as never
        }
        return (state.files ?? {
          object: "list",
          data: [],
          has_more: false,
          first_id: null,
          last_id: null,
        }) as never
      }
      if (path.startsWith("/organizations/me")) {
        return (state.context ?? context()) as never
      }
      if (path.startsWith("/catalog/models")) {
        return (state.catalog ?? CATALOG) as never
      }
      if (path.startsWith("/playground/tools")) {
        return (state.tools ?? NO_TOOLS) as never
      }
      if (path.startsWith("/playground/consent")) {
        return (state.consent ?? {
          store_conversations: false,
          store_comparisons: false,
        }) as never
      }
      if (path.includes("/messages")) {
        return (state.messages ?? { data: [] }) as never
      }
      if (path.startsWith("/playground/conversations")) {
        return (state.conversations ?? { data: [] }) as never
      }
      if (path.startsWith("/playground/comparisons")) {
        return (state.comparisons ?? { data: [] }) as never
      }
      if (path.startsWith("/playground/favorite-models")) {
        return (state.favorites ?? { model_keys: [] }) as never
      }
      if (path.startsWith("/trace-content/policy")) {
        return {
          content_available: state.contentAvailable ?? false,
          tool_output: false,
          platform_break_glass: false,
          retention_days: 30,
          session_max_age_days: 90,
        } as never
      }
      throw new Error(`unexpected read: ${path}`)
    })
  return { fetchSpy, writes }
}

/**
 * A streaming response built from the frames a gateway would emit.
 *
 * Two details are load-bearing, and both were added after a test passed
 * against a bug it was written to catch.
 *
 * Frames arrive one `pull` at a time with a macrotask between them rather than
 * all enqueued up front, so two streams are genuinely in flight at once: a
 * stream that completes before its caller returns makes every concurrency
 * assertion here vacuous.
 *
 * And the abort signal is honored, the way `fetch` honors it, by erroring the
 * body. A mock that accepts a signal and ignores it cannot fail a test about
 * cancellation, which is exactly what the compare test below needs.
 */
function sseResponse(frames: string[], signal?: AbortSignal | null): Response {
  const encoder = new TextEncoder()
  let next = 0
  const body = new ReadableStream<Uint8Array>({
    async pull(controller) {
      await new Promise((resolve) => setTimeout(resolve, 0))
      if (signal?.aborted) {
        controller.error(new DOMException("Aborted", "AbortError"))
        return
      }
      if (next >= frames.length) {
        controller.close()
        return
      }
      controller.enqueue(encoder.encode(`data: ${frames[next]}\n\n`))
      next += 1
    },
  })
  return new Response(body, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  })
}

/**
 * A stream the test drives frame by frame.
 *
 * What a self-closing stream cannot test: anything about a reply still in
 * flight, which is every cancellation rule below. `push` delivers one frame and
 * resolves once the page has folded it in, so a test can put a frame *after* a
 * transition and assert it never lands. The abort signal is honored the way
 * fetch honors it.
 */
function openStream() {
  const queue: string[] = []
  let closed = false
  let wake = () => {}
  const wait = () =>
    new Promise<void>((resolve) => {
      wake = resolve
    })
  let pending = wait()

  const spy = vi
    .spyOn(apiClient, "apiStream")
    .mockImplementation(async (_path, init) => {
      const encoder = new TextEncoder()
      const body = new ReadableStream<Uint8Array>({
        async pull(controller) {
          while (queue.length === 0 && !closed) {
            if (init?.signal?.aborted) break
            await pending
            pending = wait()
          }
          if (init?.signal?.aborted) {
            controller.error(new DOMException("Aborted", "AbortError"))
            return
          }
          const frame = queue.shift()
          if (frame === undefined) {
            controller.close()
            return
          }
          controller.enqueue(encoder.encode(`data: ${frame}\n\n`))
        },
      })
      return new Response(body, {
        status: 200,
        headers: { "Content-Type": "text/event-stream" },
      })
    })

  return {
    spy,
    async push(frame: string) {
      queue.push(frame)
      wake()
      // Let the reader drain it and React commit the fragment.
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 10))
      })
    },
    async close() {
      closed = true
      wake()
      await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 10))
      })
    },
  }
}

function mockStream(frames: string[]) {
  return vi
    .spyOn(apiClient, "apiStream")
    .mockImplementation(async (_path, init) =>
      sseResponse(frames, init?.signal),
    )
}

const delta = (content: string) =>
  JSON.stringify({ choices: [{ delta: { content } }] })

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  return render(
    <DeploymentProvider value={bootstrap()}>
      <QueryClientProvider client={client}>
        <SelectedWorkspaceProvider>
          <WorkspacePicker />
          <PlaygroundPage />
        </SelectedWorkspaceProvider>
      </QueryClientProvider>
    </DeploymentProvider>,
    { wrapper: withRouter({ url: "/playground" }) },
  )
}

beforeEach(() => {
  vi.clearAllMocks()
  localStorage.clear()
})

afterEach(() => {
  focusManager.setFocused(undefined)
  vi.restoreAllMocks()
  localStorage.clear()
})

describe("the Playground before the first question", () => {
  it("offers the model, not its provider offerings", async () => {
    // The Models page shows one entry for a model two providers serve, and the
    // picker matches it: one row, keyed by the model-level selector.
    mockApi({
      catalog: {
        ...CATALOG,
        models: [
          catalogModelSummary({
            id: "gpt-4o",
            vendor: "OpenAI",
            selector: "gpt-4o",
            selectors: ["openai:gpt-4o", "backup:gpt-4o"],
          }),
          ...CATALOG.models.slice(1),
        ],
      },
    })
    renderPage()
    await screen.findByText("Try a prompt.")
    expect(screen.getByRole("button", { name: "Model" })).toHaveTextContent(
      "gpt-4o",
    )
    await userEvent.click(screen.getByRole("button", { name: "Model" }))
    expect(screen.queryByText("openai:gpt-4o")).not.toBeInTheDocument()
    expect(screen.queryByText("backup:gpt-4o")).not.toBeInTheDocument()
  })

  it("filters comparison history from the shared History control", async () => {
    mockApi()
    renderPage()
    await screen.findByText("Try a prompt.")
    await userEvent.click(screen.getByRole("button", { name: "History" }))
    await userEvent.click(screen.getByRole("radio", { name: "Comparisons" }))
    expect(screen.getByRole("radio", { name: "Comparisons" })).toBeChecked()
    expect(await screen.findByText("No saved history yet.")).toBeInTheDocument()
  })

  it("greets, and offers the catalog's first chat model", async () => {
    mockApi()
    renderPage()

    expect(await screen.findByText("Try a prompt.")).toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Model" })).toHaveTextContent(
        "gpt-4o",
      )
    })
  })

  it("offers no model the gateway could not chat with", async () => {
    mockApi()
    renderPage()
    await screen.findByText("Try a prompt.")

    await userEvent.click(await screen.findByRole("button", { name: "Model" }))
    expect(
      await screen.findByRole("button", { name: /gpt-4o.*Selected/ }),
    ).toBeInTheDocument()
    expect(screen.queryByText("text-embedding-3-small")).not.toBeInTheDocument()
  })

  it("says what to do when the deployment serves no models", async () => {
    mockApi({ catalog: { ...CATALOG, models: [] } })
    renderPage()

    expect(
      await screen.findByText("No models to chat with"),
    ).toBeInTheDocument()
    expect(
      await screen.findByRole("link", { name: "Hosted providers" }),
    ).toHaveAttribute("href", "/admin/hosted-providers")
  })

  it("points a caller who does not operate the deployment at the organization's providers", async () => {
    mockApi({
      catalog: { ...CATALOG, models: [] },
      context: { ...context(), deployment_operator: false },
    })
    renderPage()

    expect(
      await screen.findByRole("link", { name: "Providers" }),
    ).toHaveAttribute("href", "/organization/provider-keys")
  })

  it("tells a viewer the Playground is not theirs to run", async () => {
    mockApi({
      context: organizationContext({
        role: "viewer",
        deployment_operator: false,
        workspace_memberships: [
          { workspace_id: WORKSPACE_ID, name: "Default", role: "member" },
        ],
      }) as OrganizationContext,
    })
    renderPage()

    expect(
      await screen.findByText("The Playground is not open to viewers"),
    ).toBeInTheDocument()
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument()
  })
})

describe("sending a question", () => {
  it("renders the reply as it streams in", async () => {
    // The whole reason this is SSE rather than one JSON response: the frames
    // arrive separately and the page has to fold them into one answer.
    mockApi()
    mockStream([delta("Hel"), delta("lo there"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    expect(await screen.findByText("Hello there")).toBeInTheDocument()
    // And the question is on screen above it, so the exchange reads in order.
    expect(screen.getByText("hi")).toBeInTheDocument()
  })

  it("sends the workspace and the selected model", async () => {
    mockApi()
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    const [path, init] = stream.mock.calls[0] ?? []
    expect(path).toBe(
      `/playground/chat/completions?workspace_id=${WORKSPACE_ID}`,
    )
    expect(JSON.parse(String(init?.body))).toMatchObject({
      model: "gpt-4o",
      stream: true,
      messages: [{ role: "user", content: "hi" }],
    })
  })

  it("asks to keep the prompt only once capture is switched on", async () => {
    mockApi({ contentAvailable: true })
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")
    expect(
      new Headers(stream.mock.calls[0]?.[1]?.headers).get(
        "Otari-Trace-Content",
      ),
    ).toBeNull()

    stream.mockImplementationOnce(async (_path, init) =>
      sseResponse([delta("again"), "[DONE]"], init?.signal),
    )
    await user.click(screen.getByRole("switch", { name: "Capture prompts" }))
    await user.type(screen.getByLabelText("Message"), "hi again")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("again")
    expect(
      new Headers(stream.mock.calls[1]?.[1]?.headers).get(
        "Otari-Trace-Content",
      ),
    ).toBe("keep")
  })

  it("sends one conversation id per chat, and a new one after New chat", async () => {
    mockApi()
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")
    const conversationId = (call: number) =>
      new Headers(stream.mock.calls[call]?.[1]?.headers).get(
        "Otari-Conversation-Id",
      )
    const send = async (text: string, replies: number) => {
      await user.type(screen.getByLabelText("Message"), text)
      await user.click(screen.getByRole("button", { name: "Send message" }))
      await waitFor(() =>
        expect(screen.getAllByText("ok")).toHaveLength(replies),
      )
    }

    await screen.findByLabelText("Message")
    await send("hi", 1)
    await send("and again", 2)
    expect(conversationId(0)).toMatch(/^playground-/)
    expect(conversationId(1)).toBe(conversationId(0))

    await user.click(screen.getByRole("button", { name: "New chat" }))
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "New chat",
      }),
    )
    await send("fresh", 1)
    expect(stream).toHaveBeenCalledTimes(3)
    expect(conversationId(2)).toMatch(/^playground-/)
    expect(conversationId(2)).not.toBe(conversationId(0))
  })

  it("starts a new conversation id in a compared column whose model changes", async () => {
    mockApi({
      catalog: catalogResponse([
        ...CATALOG.models,
        catalogModelSummary({
          id: "gemini-2.5-pro",
          vendor: "Google",
          selector: "gemini-2.5-pro",
          selectors: ["gemini:gemini-2.5-pro"],
        }),
      ]),
    })
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")
    // Each request's conversation id, by the model it was sent to.
    const conversationIds = (from: number) =>
      Object.fromEntries(
        stream.mock.calls
          .slice(from)
          .map((call) => [
            JSON.parse(String(call[1]?.body)).model,
            new Headers(call[1]?.headers).get("Otari-Conversation-Id"),
          ]),
      )
    const pickB = async (model: string) => {
      await user.click(screen.getByRole("button", { name: "Model B" }))
      await user.click(
        await screen.findByRole("button", { name: new RegExp(`^${model}`) }),
      )
    }
    const send = async (text: string) => {
      await user.type(screen.getByLabelText("Message"), text)
      await user.click(screen.getByRole("button", { name: "Send message" }))
    }

    await user.click(screen.getByRole("radio", { name: "Compare" }))
    await pickB("claude-sonnet-4")
    await send("first")
    await waitFor(() => expect(stream).toHaveBeenCalledTimes(2))
    const before = conversationIds(0)

    await pickB("gemini-2.5-pro")
    await send("second")
    await waitFor(() => expect(stream).toHaveBeenCalledTimes(4))
    const after = conversationIds(2)

    expect(before["gpt-4o"]).toMatch(/^playground-/)
    expect(after["gpt-4o"]).toBe(before["gpt-4o"])
    expect(after["gemini-2.5-pro"]).toMatch(/^playground-/)
    expect(after["gemini-2.5-pro"]).not.toBe(before["claude-sonnet-4"])
  })

  it("regenerates a completed column while the other column is streaming", async () => {
    mockApi()
    const ongoing = openStream()
    ongoing.spy.mockImplementationOnce(async (_path, init) =>
      sseResponse([delta("Completed A"), "[DONE]"], init?.signal),
    )
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(screen.getByRole("radio", { name: "Compare" }))
    await user.click(screen.getByRole("button", { name: "Model B" }))
    await user.click(
      await screen.findByRole("button", { name: /^claude-sonnet-4/ }),
    )
    await user.type(screen.getByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    try {
      const panelA = within(
        screen.getByRole("region", { name: "Model A response" }),
      )
      await panelA.findByText("Completed A")
      expect(
        screen.getByRole("button", { name: "Stop generating" }),
      ).toBeVisible()
      ongoing.spy.mockImplementationOnce(async (_path, init) =>
        sseResponse([delta("Regenerated A"), "[DONE]"], init?.signal),
      )
      await user.click(
        await panelA.findByRole("button", { name: "Regenerate response" }),
      )
      await panelA.findByText("Regenerated A")
      expect(
        screen.getByRole("button", { name: "Stop generating" }),
      ).toBeVisible()
    } finally {
      await ongoing.close()
    }
  })

  it("stops only the changed column's reply in flight when its model changes", async () => {
    mockApi({
      catalog: catalogResponse([
        ...CATALOG.models,
        catalogModelSummary({
          id: "gemini-2.5-pro",
          vendor: "Google",
          selector: "gemini-2.5-pro",
          selectors: ["gemini:gemini-2.5-pro"],
        }),
      ]),
    })
    const stream = openStream()
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(screen.getByRole("radio", { name: "Compare" }))
    await user.click(screen.getByRole("button", { name: "Model B" }))
    await user.click(
      await screen.findByRole("button", { name: /^claude-sonnet-4/ }),
    )
    await user.type(screen.getByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await stream.push(delta("mid-flight"))
    await screen.findByText("mid-flight")

    await user.click(screen.getByRole("button", { name: "Model B" }))
    await user.click(
      await screen.findByRole("button", { name: /^gemini-2.5-pro/ }),
    )
    // Delivered after the change: a live stream would fold it into a column.
    await stream.push(delta("late"))
    await stream.close()

    const columnB = screen.getByRole("region", { name: "Model B response" })
    expect(within(columnB).queryByText(/late/)).not.toBeInTheDocument()
    expect(within(columnB).queryByText(/mid-flight/)).not.toBeInTheDocument()
    // Column A's stream is still open, so the frame after the change reaches it.
    expect(
      await within(
        screen.getByRole("region", { name: "Model A response" }),
      ).findByText(/late/),
    ).toBeInTheDocument()
  })

  it("offers no prompt capture where the deployment keeps no content", async () => {
    mockApi()
    renderPage()
    await screen.findByText("Try a prompt.")

    expect(
      screen.queryByRole("switch", { name: "Capture prompts" }),
    ).not.toBeInTheDocument()
  })

  it("shows the per-turn stats the final frame reported", async () => {
    mockApi()
    mockStream([
      delta("ok"),
      JSON.stringify({
        choices: [],
        usage: {
          prompt_tokens: 1200,
          completion_tokens: 34,
          total_tokens: 1234,
        },
      }),
      "[DONE]",
    ])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    expect(await screen.findByText(/1,200 in · 34 out/)).toBeInTheDocument()
  })

  it("shows the tools the gateway ran, with their arguments and results", async () => {
    mockApi()
    const activity = (payload: Record<string, unknown>) =>
      JSON.stringify({ choices: [{ delta: {} }], otari_tool_activity: payload })
    mockStream([
      activity({
        type: "tool_call",
        id: "call_1",
        name: "web_search",
        arguments: '{"query":"otari"}',
      }),
      activity({
        type: "tool_result",
        id: "call_1",
        name: "web_search",
        content: "three hits",
        truncated: false,
        is_error: false,
      }),
      delta("Found it."),
      "[DONE]",
    ])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    expect(await screen.findByText("Found it.")).toBeInTheDocument()
    const trigger = screen.getByRole("button", { name: /web_search/ })
    expect(trigger).toHaveTextContent("Done")
    await user.click(trigger)
    expect(await screen.findByText("three hits")).toBeVisible()
    expect(screen.getByText(/"query": "otari"/)).toBeVisible()
  })

  it("sends every tool attached to the message", async () => {
    mockApi({
      tools: {
        ...NO_TOOLS,
        web_search: { configured: true, enabled: true, reason: null },
        web_fetch: { configured: true, enabled: true, reason: null },
        code_execution: { configured: true, enabled: true, reason: null },
        mcp_servers: [
          {
            id: "srv-1",
            name: "Docs",
            purpose_hint: null,
            enabled: true,
            sign_in_required: false,
          },
        ],
      },
    })
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Web search" }),
    )
    await user.click(await screen.findByRole("checkbox", { name: "Web fetch" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Code execution" }),
    )
    await user.click(await screen.findByRole("checkbox", { name: "Docs" }))
    await user.keyboard("{Escape}")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    const [, init] = stream.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toMatchObject({
      tools: [
        { type: "otari_web_search" },
        { type: "otari_web_fetch" },
        { type: "otari_code_execution" },
      ],
      mcp_server_ids: ["srv-1"],
    })
  })

  it("sends web fetch alone, and shows it as a removable chip", async () => {
    mockApi({
      tools: {
        ...NO_TOOLS,
        web_fetch: { configured: true, enabled: true, reason: null },
      },
    })
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    expect(
      screen.queryByRole("checkbox", { name: "Web search" }),
    ).not.toBeInTheDocument()
    expect(screen.getByText("Reads a web page by its URL.")).toBeVisible()
    await user.click(await screen.findByRole("checkbox", { name: "Web fetch" }))
    await user.keyboard("{Escape}")

    expect(
      screen.getByRole("button", { name: "Remove Web fetch" }),
    ).toBeVisible()
    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    const [, init] = stream.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toMatchObject({
      tools: [{ type: "otari_web_fetch" }],
    })
  })

  it("shows web fetch disabled, with the reason, where the workspace turned web access off", async () => {
    mockApi({
      tools: {
        ...NO_TOOLS,
        web_fetch: {
          configured: true,
          enabled: false,
          reason: "Turned off for this workspace, with web search.",
        },
      },
    })
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    expect(
      await screen.findByRole("checkbox", { name: "Web fetch" }),
    ).toBeDisabled()
    expect(
      screen.getByText("Turned off for this workspace, with web search."),
    ).toBeVisible()
  })

  it("shows a server the caller has not signed in to as unavailable, and never attaches it", async () => {
    mockApi({
      tools: {
        ...NO_TOOLS,
        mcp_servers: [
          {
            id: "srv-1",
            name: "Drive",
            purpose_hint: null,
            enabled: true,
            sign_in_required: true,
          },
        ],
      },
    })
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    expect(
      await screen.findByRole("checkbox", { name: "Drive" }),
    ).toBeDisabled()
    expect(
      screen.getByText("Connect your account under MCP servers to use it."),
    ).toBeVisible()
    await user.keyboard("{Escape}")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    const [, init] = stream.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).not.toHaveProperty("mcp_server_ids")
  })

  it("refreshes tools before sending so a newly disabled tool is neither sent nor kept checked", async () => {
    let currentTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: { configured: true, enabled: true, reason: null },
    }
    const { fetchSpy } = mockApi({ tools: currentTools })
    const previous = fetchSpy.getMockImplementation()
    fetchSpy.mockImplementation(async (path, init) => {
      if (path.startsWith("/playground/tools")) {
        return currentTools as never
      }
      return previous?.(path, init) as never
    })

    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Web search" }),
    )
    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("button", { name: "Remove Web search" }),
    ).toBeVisible()

    // Admin disables web search in another tab without Playground reloading.
    currentTools = {
      ...NO_TOOLS,
      web_search: {
        configured: true,
        enabled: false,
        reason: "Turned off for this workspace.",
      },
    }

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    const [, init] = stream.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).not.toHaveProperty("tools")
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Remove Web search" }),
      ).not.toBeInTheDocument(),
    )
    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    expect(
      await screen.findByRole("checkbox", { name: "Web search" }),
    ).toBeDisabled()
  })

  it("refreshes tools after a stream error when a pre-send refetch failed so Regenerate succeeds", async () => {
    let toolsReadCount = 0
    const enabledTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: { configured: true, enabled: true, reason: null },
    }
    const disabledTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: {
        configured: true,
        enabled: false,
        reason: "Turned off for this workspace.",
      },
    }
    const { fetchSpy } = mockApi({ tools: enabledTools })
    const previous = fetchSpy.getMockImplementation()
    let failToolsRead = false
    let currentTools = enabledTools
    fetchSpy.mockImplementation(async (path, init) => {
      if (path.startsWith("/playground/tools")) {
        toolsReadCount += 1
        if (failToolsRead) {
          failToolsRead = false
          throw new apiClient.ApiError(503, "Temporary error")
        }
        return currentTools as never
      }
      return previous?.(path, init) as never
    })

    const streamSpy = vi
      .spyOn(apiClient, "apiStream")
      .mockRejectedValueOnce(
        new apiClient.ApiError(
          403,
          "Web search is not enabled for this workspace.",
          "web_access_disabled",
        ),
      )
      .mockImplementationOnce(async (_path, init) =>
        sseResponse([delta("recovered"), "[DONE]"], init?.signal),
      )

    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Web search" }),
    )
    await user.keyboard("{Escape}")

    // Backend disabled web search and the immediate pre-send refetch fails once.
    currentTools = disabledTools
    failToolsRead = true
    const readsBeforeSend = toolsReadCount

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    expect(
      await screen.findByText("Web search is not enabled for this workspace."),
    ).toBeInTheDocument()
    // Error callback triggers a follow-up /playground/tools read, clearing the chip.
    await waitFor(() =>
      expect(toolsReadCount).toBeGreaterThanOrEqual(readsBeforeSend + 2),
    )
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Remove Web search" }),
      ).not.toBeInTheDocument(),
    )

    await user.click(
      screen.getByRole("button", { name: "Regenerate response" }),
    )
    await screen.findByText("recovered")

    const [, retryInit] = streamSpy.mock.calls[1] ?? []
    expect(JSON.parse(String(retryInit?.body))).not.toHaveProperty("tools")
  })

  it("refreshes tools when returning focus to the Playground tab", async () => {
    let currentTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: {
        configured: true,
        enabled: false,
        reason: "Turned off for this workspace.",
      },
    }
    const { fetchSpy } = mockApi({ tools: currentTools })
    const previous = fetchSpy.getMockImplementation()
    fetchSpy.mockImplementation(async (path, init) => {
      if (path.startsWith("/playground/tools")) {
        return currentTools as never
      }
      return previous?.(path, init) as never
    })

    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    expect(
      await screen.findByRole("checkbox", { name: "Web search" }),
    ).toBeDisabled()
    await user.keyboard("{Escape}")

    currentTools = {
      ...NO_TOOLS,
      web_search: { configured: true, enabled: true, reason: null },
    }
    act(() => {
      focusManager.setFocused(false)
      focusManager.setFocused(true)
    })

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await waitFor(() =>
      expect(
        screen.getByRole("checkbox", { name: "Web search" }),
      ).toBeEnabled(),
    )
  })

  it("refreshes tools before sending when a stale cached read filtered the saved selection", async () => {
    const bothTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: { configured: true, enabled: true, reason: null },
      code_execution: { configured: true, enabled: true, reason: null },
    }
    const staleSecondTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: {
        configured: true,
        enabled: false,
        reason: "Turned off for this workspace.",
      },
      code_execution: { configured: true, enabled: true, reason: null },
    }
    let secondReadCount = 0
    let releaseStaleSecond!: (tools: PlaygroundTools) => void
    const staleSecond = new Promise<PlaygroundTools>((resolve) => {
      releaseStaleSecond = resolve
    })

    const { fetchSpy } = mockApi({ context: twoWorkspaces() })
    const previous = fetchSpy.getMockImplementation()
    fetchSpy.mockImplementation(async (path, init) => {
      if (path.startsWith(`/playground/tools?workspace_id=${WORKSPACE_ID}`)) {
        return bothTools as never
      }
      if (
        path.startsWith(`/playground/tools?workspace_id=${SECOND_WORKSPACE_ID}`)
      ) {
        secondReadCount += 1
        // Read 1 seeds Second's cache; Read 2 (on switching back) stays in flight
        // with pre-change tools; Read 3 (fresh refetch on Send) returns bothTools.
        if (secondReadCount === 1) {
          return staleSecondTools as never
        }
        if (secondReadCount === 2) {
          return staleSecond as never
        }
        return bothTools as never
      }
      return previous?.(path, init) as never
    })

    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    // Prime Second's cache first (only code execution), then move to Default.
    await user.click(screen.getByRole("button", { name: "Select Second" }))
    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    expect(
      await screen.findByRole("checkbox", { name: "Web search" }),
    ).toBeDisabled()
    await user.keyboard("{Escape}")

    await user.click(screen.getByRole("button", { name: "Select Default" }))
    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Web search" }),
    )
    await user.keyboard("{Escape}")
    expect(
      screen.getByRole("button", { name: "Remove Web search" }),
    ).toBeVisible()

    // Switch back to Second: stale cache disables Web search while background refetch is in flight.
    await user.click(screen.getByRole("button", { name: "Select Second" }))
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Remove Web search" }),
      ).not.toBeInTheDocument(),
    )

    // Send while Read 2 is still in flight: Send must start Read 3 (fresh settings),
    // not reuse the in-flight Read 2 carrying stale settings.
    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    releaseStaleSecond(staleSecondTools)

    await screen.findByText("ok")
    expect(secondReadCount).toBeGreaterThanOrEqual(3)
    const [, init] = stream.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body)).tools).toEqual([
      { type: "otari_web_search" },
    ])
  })

  it("shows busy state during pre-send tool resolution and cancels pending dispatch on Stop", async () => {
    const enabledTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: { configured: true, enabled: true, reason: null },
      files: { configured: true, enabled: true, reason: null },
    }
    const { fetchSpy } = mockApi({
      tools: enabledTools,
      upload: (file) => {
        if (file.name === "bad.txt") {
          throw new apiClient.ApiError(413, "File exceeds maximum upload size")
        }
        return uploaded(file)
      },
    })
    const previous = fetchSpy.getMockImplementation()

    const stream = mockStream([delta("first reply"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Web search" }),
    )
    await user.keyboard("{Escape}")

    await user.type(await screen.findByLabelText("Message"), "first")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("first reply")
    expect(
      screen.getByRole("button", { name: "Regenerate response" }),
    ).toBeInTheDocument()

    // Pause the next pre-send tool refetch.
    let resolvePendingTools!: (tools: PlaygroundTools) => void
    const pendingToolsPromise = new Promise<PlaygroundTools>((resolve) => {
      resolvePendingTools = resolve
    })
    fetchSpy.mockImplementation(async (path, init) => {
      if (path.startsWith("/playground/tools")) {
        return pendingToolsPromise as never
      }
      return previous?.(path, init) as never
    })

    const callsBefore = stream.mock.calls.length
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')
    if (!input) throw new Error("no file input")
    await user.upload(
      input,
      new File(["quarterly numbers"], "report.txt", { type: "text/plain" }),
    )
    await screen.findByRole("button", { name: "Remove report.txt" })
    // Raise a prior upload error before submitting.
    fireEvent.drop(screen.getByLabelText("Message"), {
      dataTransfer: {
        types: ["Files"],
        files: [new File(["too big"], "bad.txt", { type: "text/plain" })],
      },
    })
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "File exceeds maximum upload size",
    )

    await user.type(screen.getByLabelText("Message"), "second")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    // While tool resolution is pending, Stop is shown and Regenerate is hidden.
    const stopButton = await screen.findByRole("button", {
      name: "Stop generating",
    })
    expect(
      screen.getByRole("button", { name: "Remove Web search" }),
    ).toBeDisabled()
    expect(
      screen.queryByRole("button", { name: "Regenerate response" }),
    ).not.toBeInTheDocument()

    await user.click(stopButton)
    expect(
      await screen.findByRole("button", { name: "Send message" }),
    ).toBeInTheDocument()

    resolvePendingTools(enabledTools)
    await act(async () => {
      await pendingToolsPromise
    })
    expect(screen.getByLabelText("Message")).toHaveValue("second")
    expect(
      screen.getByRole("button", { name: "Remove report.txt" }),
    ).toBeInTheDocument()
    expect(screen.getByRole("alert")).toHaveTextContent(
      "File exceeds maximum upload size",
    )
    expect(stream.mock.calls.length).toBe(callsBefore)
  })

  it("preserves upload errors raised during tool resolution and omits attachments removed before dispatch", async () => {
    const enabledTools: PlaygroundTools = {
      ...NO_TOOLS,
      web_search: { configured: true, enabled: true, reason: null },
      files: { configured: true, enabled: true, reason: null },
    }
    const { fetchSpy } = mockApi({
      tools: enabledTools,
      upload: (file) => {
        if (file.name === "bad.txt") {
          throw new apiClient.ApiError(413, "Upload rejected during tool check")
        }
        return uploaded(file)
      },
    })
    const previous = fetchSpy.getMockImplementation()

    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Web search" }),
    )
    await user.keyboard("{Escape}")

    const input = document.querySelector<HTMLInputElement>('input[type="file"]')
    if (!input) throw new Error("no file input")
    await user.upload(
      input,
      new File(["quarterly numbers"], "report.txt", { type: "text/plain" }),
    )
    await screen.findByRole("button", { name: "Remove report.txt" })

    let resolvePendingTools!: (tools: PlaygroundTools) => void
    const pendingToolsPromise = new Promise<PlaygroundTools>((resolve) => {
      resolvePendingTools = resolve
    })
    fetchSpy.mockImplementation(async (path, init) => {
      if (path.startsWith("/playground/tools")) {
        return pendingToolsPromise as never
      }
      return previous?.(path, init) as never
    })

    await user.type(screen.getByLabelText("Message"), "second")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByRole("button", { name: "Stop generating" })

    // Remove the attached file and fail a newly dropped upload while tool resolution is awaiting.
    await user.click(screen.getByRole("button", { name: "Remove report.txt" }))
    expect(
      screen.queryByRole("button", { name: "Remove report.txt" }),
    ).not.toBeInTheDocument()

    fireEvent.drop(screen.getByLabelText("Message"), {
      dataTransfer: {
        types: ["Files"],
        files: [new File(["bad"], "bad.txt", { type: "text/plain" })],
      },
    })
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Upload rejected during tool check",
    )

    resolvePendingTools(enabledTools)
    await screen.findByText("ok")

    expect(screen.getByRole("alert")).toHaveTextContent(
      "Upload rejected during tool check",
    )
    const [, init] = stream.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body)).messages[0]).toEqual({
      role: "user",
      content: "second",
    })
  })

  it("stops on request, keeping what had arrived and reporting no failure", async () => {
    // Somebody pressing Stop already knows why it stopped, so the partial reply
    // stays as it is and nothing is reported as an error.
    mockApi()
    mockStream([delta("partial "), delta("and more"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    await user.click(
      await screen.findByRole("button", { name: "Stop generating" }),
    )

    // Send is offered again, which is how the page says the request is over.
    expect(
      await screen.findByRole("button", { name: "Send message" }),
    ).toBeInTheDocument()
    expect(screen.getByText(/partial/)).toBeInTheDocument()
    expect(screen.queryByText(/Aborted/)).not.toBeInTheDocument()
  })

  it("ignores an API error raised after stopping a tool-bearing request", async () => {
    const { fetchSpy } = mockApi({
      tools: {
        ...NO_TOOLS,
        web_search: { configured: true, enabled: true, reason: null },
      },
    })
    const stream = vi.spyOn(apiClient, "apiStream").mockImplementation(
      (_path, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener(
            "abort",
            () => reject(new apiClient.ApiError(403, "Forbidden")),
            { once: true },
          )
        }),
    )
    const readCount = () =>
      fetchSpy.mock.calls.filter(([path]) =>
        path.startsWith("/playground/tools"),
      ).length
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Add tools" }))
    await user.click(
      await screen.findByRole("checkbox", { name: "Web search" }),
    )
    await user.keyboard("{Escape}")
    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await waitFor(() => expect(stream).toHaveBeenCalledTimes(1))
    const readsBeforeStop = readCount()

    await user.click(screen.getByRole("button", { name: "Stop generating" }))
    await screen.findByRole("button", { name: "Send message" })

    expect(screen.queryByText("Forbidden")).not.toBeInTheDocument()
    expect(readCount()).toBe(readsBeforeStop)
  })

  it("offers Regenerate on a reply that failed before its first token", async () => {
    // The moment somebody most wants to retry. Gating the action row on the
    // response alone hid it exactly then, because a failure before the first
    // token leaves the content empty.
    mockApi()
    mockStream([JSON.stringify({ error: "Upstream refused" })])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    expect(await screen.findByText("Upstream refused")).toBeInTheDocument()
    expect(
      screen.getByRole("button", { name: "Regenerate response" }),
    ).toBeInTheDocument()
    // And no Copy, because there is nothing to copy.
    expect(
      screen.queryByRole("button", { name: "Copy response" }),
    ).not.toBeInTheDocument()
  })

  it("hands a refusal's status and code to the error action", async () => {
    mockApi()
    vi.spyOn(apiClient, "apiStream").mockRejectedValue(
      new apiClient.ApiError(
        402,
        "Insufficient funds ($0.00) to serve this request.",
        "insufficient_funds",
      ),
    )
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    // The base text stays as it was; the action is beneath it.
    expect(
      await screen.findByText(
        "Insufficient funds ($0.00) to serve this request.",
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText("action for 402 insufficient_funds"),
    ).toBeInTheDocument()
  })

  it("reports a mid-stream failure on the conversation", async () => {
    // A failure after the headers arrives as a frame, because the status is
    // already 200 by then. It belongs where the answer would have been.
    mockApi()
    mockStream([
      delta("partial"),
      JSON.stringify({ error: "Upstream refused" }),
    ])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    expect(await screen.findByText("Upstream refused")).toBeInTheDocument()
    expect(screen.getByText("partial")).toBeInTheDocument()
  })
})

describe("retention consent", () => {
  it("asks before the first save, then saves", async () => {
    // The page asks at the moment it needs the grant. The server refuses a save
    // without one either way, so this is the prompt rather than the gate.
    const { writes } = mockApi()
    mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    await user.click(screen.getByRole("button", { name: "History" }))
    await user.click(screen.getByRole("button", { name: "Save current chat" }))
    expect(
      await screen.findByText("Save this conversation?"),
    ).toBeInTheDocument()

    await user.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => {
      expect(
        writes.some(
          (write) =>
            write.url === "/playground/consent" &&
            (write.body as { store_conversations?: boolean })
              .store_conversations === true,
        ),
      ).toBe(true)
    })
    await waitFor(() => {
      const save = writes.find(
        (write) => write.url === "/playground/conversations",
      )
      expect(save?.body).toMatchObject({
        workspace_id: WORKSPACE_ID,
        model: "gpt-4o",
        title: "hi",
      })
    })
  })

  it("does not ask again once it has been granted", async () => {
    const { writes } = mockApi({
      consent: { store_conversations: true, store_comparisons: false },
    })
    mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    await user.click(screen.getByRole("button", { name: "History" }))
    await user.click(screen.getByRole("button", { name: "Save current chat" }))

    await waitFor(() => {
      expect(
        writes.some((write) => write.url === "/playground/conversations"),
      ).toBe(true)
    })
    expect(
      screen.queryByText("Save this conversation?"),
    ).not.toBeInTheDocument()
  })
})

describe("comparing two models", () => {
  it("waits for model B even when Enter is pressed", async () => {
    mockApi()
    const stream = mockStream([delta("answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")
    await user.click(screen.getByRole("radio", { name: "Compare" }))
    await user.type(
      screen.getByLabelText("Message"),
      "Compare these answers{Enter}",
    )
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled()
    expect(stream).not.toHaveBeenCalled()
    expect(screen.getByLabelText("Message")).toHaveValue(
      "Compare these answers",
    )
    await user.click(screen.getByRole("button", { name: "Model B" }))
    expect(screen.getByRole("button", { name: "gpt-4o" })).toBeDisabled()
    await user.click(await screen.findByText("claude-sonnet-4"))
    expect(screen.getByRole("button", { name: "Send message" })).toBeEnabled()
  })

  it("asks both models and offers a rating once both answer", async () => {
    mockApi()
    // Two frames, so an answer cut short is observable: a panel aborted after
    // the first would show "an " and never "an answer".
    mockStream([delta("an "), delta("answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("radio", { name: "Compare" }))
    expect(
      await screen.findByRole("button", { name: "Model A" }),
    ).toBeInTheDocument()
    // Model B is an explicit choice before either request can start.
    expect(screen.getByRole("button", { name: "Model B" })).toHaveTextContent(
      "Choose a model",
    )

    await user.click(screen.getByRole("button", { name: "Model B" }))
    await user.click(await screen.findByText("claude-sonnet-4"))
    await user.type(screen.getByLabelText("Message"), "which?")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    // Both columns answer. Asserted directly rather than only through the
    // rating bar, because the failure this catches is specifically one panel
    // cancelling the other: the two streams run at once, and an earlier version
    // shared one abort controller, so starting B stopped A mid-sentence.
    // `waitFor` on the count, not `findAllByText` then a length assertion:
    // the two panels stream independently, so a `find` resolves on whichever
    // answered first and the length is then read one short.
    await waitFor(() =>
      expect(screen.getAllByText("an answer")).toHaveLength(2),
    )
    expect(
      await screen.findByRole("button", { name: "Model A answered better" }),
    ).toBeInTheDocument()
  })

  it("can record a tie, which the stored vocabulary has always had", async () => {
    const { writes } = mockApi({
      consent: { store_conversations: false, store_comparisons: true },
    })
    mockStream([delta("an answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(screen.getByRole("radio", { name: "Compare" }))
    await user.click(screen.getByRole("button", { name: "Model B" }))
    await user.click(await screen.findByText("claude-sonnet-4"))
    await user.type(screen.getByLabelText("Message"), "which?")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await user.click(
      await screen.findByRole("button", {
        name: "Both answered equally well",
      }),
    )

    await waitFor(() => {
      expect(
        writes.find((write) => write.url === "/playground/comparisons")?.body,
      ).toMatchObject({ preference: "tie" })
    })
  })

  it("records the rating with both answers", async () => {
    const { writes } = mockApi({
      consent: { store_conversations: false, store_comparisons: true },
    })
    mockStream([delta("an answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("radio", { name: "Compare" }))
    await user.click(screen.getByRole("button", { name: "Model B" }))
    await user.click(await screen.findByText("claude-sonnet-4"))
    await user.type(screen.getByLabelText("Message"), "which?")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await user.click(
      await screen.findByRole("button", { name: "Model B answered better" }),
    )

    await waitFor(() => {
      const rating = writes.find(
        (write) => write.url === "/playground/comparisons",
      )
      expect(rating?.body).toMatchObject({
        workspace_id: WORKSPACE_ID,
        user_question: "which?",
        model_a: "gpt-4o",
        model_a_answer: "an answer",
        model_b_answer: "an answer",
        preference: "model_b",
      })
    })
  })

  it("does not dismiss a fresh rating with the previous one's timer", async () => {
    // The acknowledgement clears itself after RATING_ACKNOWLEDGEMENT_MS. Anything
    // that moves the rating state in the meantime (regenerating an answer, which
    // makes the exchange different from the one that was rated) has to cancel it,
    // or the pending dismissal lands on a fresh unrated exchange and takes the
    // rating controls away from under the operator.
    vi.useFakeTimers({ shouldAdvanceTime: true })
    try {
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
      mockApi({
        consent: { store_conversations: false, store_comparisons: true },
      })
      mockStream([delta("an answer"), "[DONE]"])
      renderPage()
      await screen.findByText("Try a prompt.")

      await user.click(await screen.findByRole("radio", { name: "Compare" }))
      await user.click(screen.getByRole("button", { name: "Model B" }))
      await user.click(await screen.findByText("claude-sonnet-4"))
      await user.type(screen.getByLabelText("Message"), "which?")
      await user.click(screen.getByRole("button", { name: "Send message" }))
      await user.click(
        await screen.findByRole("button", { name: "Model B answered better" }),
      )
      await screen.findByText("Recorded. Thanks for the feedback.")

      // Regenerate: the exchange on screen is no longer the one that was rated,
      // so the rating controls come back and the pending dismissal is stale.
      mockStream([delta("a different answer"), "[DONE]"])
      await user.click(
        (
          await screen.findAllByRole("button", { name: "Regenerate response" })
        )[0],
      )
      await screen.findByRole("button", { name: "Model B answered better" })

      await act(async () => {
        await vi.advanceTimersByTimeAsync(RATING_ACKNOWLEDGEMENT_MS + 500)
      })

      expect(
        screen.getByRole("button", { name: "Model B answered better" }),
      ).toBeInTheDocument()
    } finally {
      vi.useRealTimers()
    }
  })

  it("starts both columns level, clearing what single view had", async () => {
    // The two models are each sent their own column's history, so a column
    // carrying an earlier conversation answers a different prompt from the one
    // beside it, and a rating over that pair is a judgment on an unequal
    // contest. otari.ai's original kept the first panel's transcript; this
    // deliberately does not.
    mockApi()
    mockStream([delta("an answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "asked before")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    expect(await screen.findByText("asked before")).toBeInTheDocument()

    await user.click(screen.getByRole("radio", { name: "Compare" }))
    await screen.findByRole("button", { name: "Model A" })

    expect(screen.queryByText("asked before")).not.toBeInTheDocument()
    expect(
      await screen.findByText("Choose model B to start comparing."),
    ).toBeInTheDocument()
  })

  it("offers no Save while comparing, because there is no one conversation", async () => {
    mockApi()
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("radio", { name: "Compare" }))
    await screen.findByRole("button", { name: "Model A" })
    expect(
      screen.queryByRole("button", { name: "Save current chat" }),
    ).not.toBeInTheDocument()
  })
})

describe("state that must not outlive what produced it", () => {
  it("does not start a second reply when Enter is pressed mid-stream", async () => {
    // The send control becomes Stop while a reply is in flight, so the button
    // path is safe and Enter is the one that is not. Two streams into one panel
    // interleave their fragments into a single turn.
    mockApi()
    const stream = openStream()
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await stream.push(delta("still going"))
    await screen.findByText("still going")
    // The reply is in flight: the composer offers Stop rather than Send.
    expect(
      screen.getByRole("button", { name: "Stop generating" }),
    ).toBeInTheDocument()

    // Re-queried, not reused: the welcome screen and the conversation render
    // their own composer, so the node captured before the first reply is
    // detached by now and typing into it would reach nothing. That is what made
    // an earlier version of this test pass against the missing guard.
    await user.type(screen.getByLabelText("Message"), "again")
    await user.keyboard("{Enter}")

    expect(stream.spy).toHaveBeenCalledTimes(1)
    await stream.close()
  })

  it("cancels a reply in flight before it can land in another layout", async () => {
    // A fragment arriving after the switch would repopulate a column that
    // entering comparison had just cleared.
    mockApi()
    const stream = openStream()
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await stream.push(delta("mid-flight"))
    await screen.findByText("mid-flight")

    await user.click(screen.getByRole("radio", { name: "Compare" }))
    await screen.findByRole("button", { name: "Model A" })

    // The frame that matters: one delivered *after* the switch. An uncancelled
    // stream folds it into the panel that was just cleared.
    await stream.push(delta(" and more"))
    await stream.close()

    expect(screen.queryByText(/mid-flight/)).not.toBeInTheDocument()
    expect(
      screen.getByText("Choose model B to start comparing."),
    ).toBeInTheDocument()
  })

  it("starts over when the selected workspace changes", async () => {
    // A transcript belongs to the workspace whose credentials answered it.
    // Carrying it across would save it under the new workspace and send its
    // history to a model the new catalog may not serve.
    mockApi({ context: twoWorkspaces() })
    mockStream([delta("first workspace answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("first workspace answer")

    await user.click(screen.getByRole("button", { name: "Select Second" }))

    expect(await screen.findByText("Try a prompt.")).toBeInTheDocument()
    expect(screen.queryByText("first workspace answer")).not.toBeInTheDocument()
  })

  it("asks before switching model with a transcript on screen", async () => {
    // Each request carries the panel's whole history, so the new model would be
    // answering the old one's conversation, and a save would label that
    // transcript with one model when two answered it.
    mockApi()
    mockStream([delta("first answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("first answer")

    await user.click(screen.getByLabelText("Model", { exact: true }))
    await user.click(await screen.findByText("claude-sonnet-4"))

    expect(
      await screen.findByText("Switch model and start over?"),
    ).toBeInTheDocument()
    // Still the old model until they confirm.
    expect(screen.getByLabelText("Model", { exact: true })).toHaveTextContent(
      "gpt-4o",
    )

    await user.click(screen.getByRole("button", { name: "Switch model" }))
    expect(screen.getByLabelText("Model", { exact: true })).toHaveTextContent(
      "claude-sonnet-4",
    )
    expect(screen.queryByText("first answer")).not.toBeInTheDocument()
  })

  it("switches straight away on an empty panel", async () => {
    mockApi()
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByLabelText("Model", { exact: true }))
    await user.click(await screen.findByText("claude-sonnet-4"))

    expect(
      screen.queryByText("Switch model and start over?"),
    ).not.toBeInTheDocument()
    expect(screen.getByLabelText("Model", { exact: true })).toHaveTextContent(
      "claude-sonnet-4",
    )
  })
})

describe("when a write fails", () => {
  it("reports a refused save rather than doing nothing", async () => {
    // The Save control has no state of its own to report a failure with, so
    // without this the press looks like it worked.
    const { fetchSpy } = mockApi({
      consent: { store_conversations: true, store_comparisons: false },
    })
    mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.type(await screen.findByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    const previous = fetchSpy.getMockImplementation()
    fetchSpy.mockImplementation(async (path, init) => {
      if (path === "/playground/conversations" && init?.method === "POST") {
        throw new apiClient.ApiError(
          403,
          "Saving conversations requires consent.",
        )
      }
      return previous?.(path, init) as never
    })

    await user.click(screen.getByRole("button", { name: "History" }))
    await user.click(screen.getByRole("button", { name: "Save current chat" }))

    expect(
      await screen.findByText("Saving conversations requires consent."),
    ).toBeInTheDocument()
  })

  it("reports a transcript that would not load", async () => {
    // The click handler cannot throw: it would be an unhandled rejection and
    // the dialog would simply do nothing.
    const SAVED = {
      id: "conv-1",
      workspace_id: WORKSPACE_ID,
      title: "How does OAuth work",
      model: "gpt-4o",
      message_count: 2,
      created_at: "2026-01-01T00:00:00Z",
    }
    const { fetchSpy } = mockApi({
      consent: { store_conversations: true, store_comparisons: true },
      conversations: { data: [SAVED] },
    })
    const previous = fetchSpy.getMockImplementation()
    fetchSpy.mockImplementation(async (path, init) => {
      if (path.includes("/messages")) {
        throw new apiClient.ApiError(404, "Conversation not found")
      }
      return previous?.(path, init) as never
    })
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "History" }))
    const dialog = await screen.findByRole("dialog")
    await user.click(
      within(dialog).getByRole("button", { name: /^How does OAuth work/ }),
    )

    expect(
      await screen.findByText("Conversation not found"),
    ).toBeInTheDocument()
  })
})

describe("history", () => {
  it("opens an empty history before the first save", async () => {
    mockApi()
    renderPage()
    await screen.findByText("Try a prompt.")

    await userEvent.click(screen.getByRole("button", { name: "History" }))
    expect(await screen.findByText("No saved history yet.")).toBeInTheDocument()
  })

  it("falls back to a servable model when the saved one is gone", async () => {
    mockApi({
      consent: { store_conversations: true, store_comparisons: true },
      conversations: {
        data: [
          {
            id: "conv-2",
            workspace_id: WORKSPACE_ID,
            title: "Asked a retired model",
            // Not in CATALOG, which is what a transcript outliving its model
            // looks like: restoring the key would leave the picker blank while
            // Send still dispatched it.
            model: "openai:gpt-4-retired",
            message_count: 1,
            created_at: "2026-01-01T00:00:00Z",
          },
        ],
      },
      messages: {
        data: [
          { role: "user", content: "Asked a retired model", attachments: [] },
        ],
      },
    })
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("button", { name: "History" }))
    const dialog = await screen.findByRole("dialog")
    await user.click(
      within(dialog).getByRole("button", { name: /^Asked a retired model/ }),
    )

    const picker = await screen.findByRole("button", { name: "Model" })
    expect(picker).toHaveTextContent("gpt-4o")
    expect(picker).not.toHaveTextContent("gpt-4-retired")
  })

  it("loads a saved transcript with its model and exits comparison", async () => {
    const SAVED = {
      id: "conv-1",
      workspace_id: WORKSPACE_ID,
      title: "How does OAuth work",
      model: "claude-sonnet-4",
      message_count: 2,
      created_at: "2026-01-01T00:00:00Z",
    }
    mockApi({
      consent: { store_conversations: true, store_comparisons: true },
      conversations: { data: [SAVED] },
      messages: {
        data: [
          { role: "user", content: "How does OAuth work", attachments: [] },
          {
            role: "assistant",
            content: "It delegates authorization.",
            attachments: [],
          },
        ],
      },
    })
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")
    await user.click(screen.getByRole("radio", { name: "Compare" }))

    await user.click(await screen.findByRole("button", { name: "History" }))
    const dialog = await screen.findByRole("dialog")
    // Anchored, so it picks the row and not the delete beside it, whose name
    // is `Delete conversation "How does OAuth work"`.
    await user.click(
      within(dialog).getByRole("button", { name: /^How does OAuth work/ }),
    )

    expect(
      await screen.findByText("It delegates authorization."),
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Model" })).toHaveTextContent(
      "claude-sonnet-4",
    )
    expect(
      screen.queryByRole("button", { name: "Model B" }),
    ).not.toBeInTheDocument()
    expect(screen.getByRole("radio", { name: "Compare" })).toBeInTheDocument()
  })
})

describe("attaching files", () => {
  const report = () =>
    new File(["quarterly numbers"], "report.txt", { type: "text/plain" })

  function fileInput(): HTMLInputElement {
    const input = document.querySelector<HTMLInputElement>('input[type="file"]')
    if (!input) throw new Error("no file input")
    return input
  }

  function sentMessages(stream: ReturnType<typeof mockStream>, call = 0) {
    const init = stream.mock.calls[call]?.[1]
    return JSON.parse(String(init?.body)).messages
  }

  it("offers no attach control where the deployment serves no uploads", async () => {
    mockApi()
    renderPage()
    await screen.findByText("Try a prompt.")
    expect(
      screen.queryByRole("button", { name: "Attach files" }),
    ).not.toBeInTheDocument()
  })

  it("uploads a chosen file and sends it as a file part beside the text", async () => {
    const { writes } = mockApi({ tools: FILES_ON })
    const stream = mockStream([delta("summary"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("button", { name: "Attach files" })

    await user.upload(fileInput(), report())
    const chips = await screen.findByRole("list", { name: "Attached files" })
    expect(within(chips).getByText("report.txt")).toBeInTheDocument()
    expect(within(chips).getByText("17 B")).toBeInTheDocument()
    expect(writes[0]?.url).toBe(
      `/playground/files?workspace_id=${WORKSPACE_ID}`,
    )

    await user.type(screen.getByLabelText("Message"), "Summarize this")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("summary")

    expect(sentMessages(stream)).toEqual([
      {
        role: "user",
        content: [
          { type: "text", text: "Summarize this" },
          {
            type: "file",
            file: { file_id: "file-report.txt", filename: "report.txt" },
          },
        ],
      },
    ])
    // The chip moved from the composer into the sent question.
    const question = screen.getByRole("article", { name: "Your message" })
    expect(within(question).getByText("report.txt")).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: "Remove report.txt" }),
    ).not.toBeInTheDocument()
  })

  it("sends without a file whose chip was removed", async () => {
    mockApi({ tools: FILES_ON })
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("button", { name: "Attach files" })

    await user.upload(fileInput(), report())
    await user.click(
      await screen.findByRole("button", { name: "Remove report.txt" }),
    )
    await user.type(screen.getByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    expect(sentMessages(stream)).toEqual([{ role: "user", content: "hi" }])
  })

  it("reports a refused upload in the composer and drops its chip", async () => {
    mockApi({
      tools: FILES_ON,
      upload: () => {
        throw new apiClient.ApiError(
          413,
          "File exceeds maximum upload size of 1 MB",
        )
      },
    })
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("button", { name: "Attach files" })

    await user.upload(fileInput(), report())

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "File exceeds maximum upload size of 1 MB",
    )
    expect(
      screen.queryByRole("list", { name: "Attached files" }),
    ).not.toBeInTheDocument()
  })

  it("attaches a file dropped on the page", async () => {
    mockApi({ tools: FILES_ON })
    renderPage()
    await screen.findByRole("button", { name: "Attach files" })

    const dataTransfer = { types: ["Files"], files: [report()] }
    const page = screen.getByText("Try a prompt.")
    fireEvent.dragEnter(page, { dataTransfer })
    expect(screen.getByText("Drop files to attach them")).toBeInTheDocument()
    fireEvent.drop(page, { dataTransfer })

    const chips = await screen.findByRole("list", { name: "Attached files" })
    expect(within(chips).getByText("report.txt")).toBeInTheDocument()
    expect(
      screen.queryByText("Drop files to attach them"),
    ).not.toBeInTheDocument()
  })

  it("holds a question to ten files when two drops land before a render", async () => {
    mockApi({ tools: FILES_ON })
    renderPage()
    await screen.findByRole("button", { name: "Attach files" })

    const page = screen.getByText("Try a prompt.")
    const drop = (prefix: string) => ({
      dataTransfer: {
        types: ["Files"],
        files: Array.from(
          { length: 6 },
          (_, index) => new File(["x"], `${prefix}-${index}.txt`),
        ),
      },
    })
    // One batch, so the second drop runs before React re-renders the first.
    act(() => {
      fireEvent.drop(page, drop("first"))
      fireEvent.drop(page, drop("second"))
    })

    const chips = await screen.findByRole("list", { name: "Attached files" })
    await waitFor(() =>
      expect(within(chips).getAllByRole("listitem")).toHaveLength(10),
    )
    expect(screen.getByRole("alert")).toHaveTextContent(
      "A message can carry at most 10 files.",
    )
  })

  it("sends the file to both models when comparing", async () => {
    mockApi({ tools: FILES_ON })
    const stream = mockStream([delta("an answer"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByText("Try a prompt.")

    await user.click(await screen.findByRole("radio", { name: "Compare" }))
    await user.click(screen.getByRole("button", { name: "Model B" }))
    await user.click(await screen.findByText("claude-sonnet-4"))
    await user.upload(fileInput(), report())
    await screen.findByRole("button", { name: "Remove report.txt" })
    await user.type(screen.getByLabelText("Message"), "which?")
    await user.click(screen.getByRole("button", { name: "Send message" }))

    await waitFor(() =>
      expect(screen.getAllByText("an answer")).toHaveLength(2),
    )
    for (const call of [0, 1]) {
      expect(sentMessages(stream, call)[0].content[1]).toEqual({
        type: "file",
        file: { file_id: "file-report.txt", filename: "report.txt" },
      })
    }
  })

  it("keeps the attachments with a saved turn", async () => {
    const { writes } = mockApi({
      tools: FILES_ON,
      consent: { store_conversations: true, store_comparisons: false },
    })
    mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole("button", { name: "Attach files" })

    await user.upload(fileInput(), report())
    await screen.findByRole("button", { name: "Remove report.txt" })
    await user.type(screen.getByLabelText("Message"), "hi")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")
    await user.click(screen.getByRole("button", { name: "History" }))
    await user.click(screen.getByRole("button", { name: "Save current chat" }))

    await waitFor(() =>
      expect(
        writes.find((write) => write.url === "/playground/conversations"),
      ).toBeDefined(),
    )
    const saved = writes.find(
      (write) => write.url === "/playground/conversations",
    )?.body as { messages: { attachments?: unknown }[] }
    expect(saved.messages[0]?.attachments).toEqual([
      { file_id: "file-report.txt", filename: "report.txt", bytes: 17 },
    ])
  })
})

describe("the files dialog", () => {
  const earlier: PlaygroundFile = {
    id: "file-old",
    object: "file",
    bytes: 2048,
    created_at: 1_700_000_000,
    expires_at: null,
    filename: "notes.pdf",
    purpose: "user_data",
  }
  const listing: PlaygroundFiles = {
    object: "list",
    data: [earlier],
    has_more: false,
    first_id: earlier.id,
    last_id: earlier.id,
  }

  it("is not offered where the deployment serves no uploads", async () => {
    mockApi()
    renderPage()
    await screen.findByText("Try a prompt.")
    expect(
      screen.queryByRole("button", { name: "Files" }),
    ).not.toBeInTheDocument()
  })

  it("attaches a file uploaded earlier to the next question", async () => {
    mockApi({ tools: FILES_ON, files: listing })
    const stream = mockStream([delta("ok"), "[DONE]"])
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Files" }))
    const dialog = await screen.findByRole("dialog", { name: "Files" })
    expect(within(dialog).getByText("notes.pdf")).toBeInTheDocument()
    expect(within(dialog).getByText(/^2 kB ·/)).toBeInTheDocument()
    await user.click(
      within(dialog).getByRole("button", { name: "Attach notes.pdf" }),
    )
    // Not offered twice for one question.
    expect(
      within(dialog).getByRole("button", { name: "Attach notes.pdf" }),
    ).toBeDisabled()
    await user.click(
      within(dialog).getAllByRole("button", {
        name: "Close",
      })[0] as HTMLElement,
    )

    expect(
      await screen.findByRole("button", { name: "Remove notes.pdf" }),
    ).toBeInTheDocument()
    await user.type(screen.getByLabelText("Message"), "Read it")
    await user.click(screen.getByRole("button", { name: "Send message" }))
    await screen.findByText("ok")

    const init = stream.mock.calls[0]?.[1]
    expect(JSON.parse(String(init?.body)).messages[0].content[1]).toEqual({
      type: "file",
      file: { file_id: "file-old", filename: "notes.pdf" },
    })
  })

  it("loads later pages of uploads on request", async () => {
    const later: PlaygroundFile = {
      ...earlier,
      id: "file-older",
      filename: "archive.pdf",
    }
    const { fetchSpy } = mockApi({
      tools: FILES_ON,
      files: (path) =>
        path.includes("after=file-old")
          ? {
              object: "list",
              data: [later],
              has_more: false,
              first_id: later.id,
              last_id: later.id,
            }
          : { ...listing, has_more: true },
    })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Files" }))
    const dialog = await screen.findByRole("dialog", { name: "Files" })
    expect(within(dialog).queryByText("archive.pdf")).not.toBeInTheDocument()
    await user.click(
      within(dialog).getByRole("button", { name: "Load more files" }),
    )

    expect(await within(dialog).findByText("archive.pdf")).toBeInTheDocument()
    expect(within(dialog).getByText("notes.pdf")).toBeInTheDocument()
    expect(
      within(dialog).queryByRole("button", { name: "Load more files" }),
    ).not.toBeInTheDocument()
    expect(fetchSpy).toHaveBeenCalledWith(
      `/playground/files?workspace_id=${WORKSPACE_ID}&after=file-old`,
    )
  })

  it("deletes a file after a confirm, and takes it off the next question", async () => {
    const { writes } = mockApi({ tools: FILES_ON, files: listing })
    const user = userEvent.setup()
    renderPage()

    await user.click(await screen.findByRole("button", { name: "Files" }))
    const dialog = await screen.findByRole("dialog", { name: "Files" })
    await user.click(
      within(dialog).getByRole("button", { name: "Attach notes.pdf" }),
    )
    await user.click(
      within(dialog).getByRole("button", { name: "Delete notes.pdf" }),
    )
    await user.click(
      await screen.findByRole("button", { name: "Delete permanently" }),
    )

    await waitFor(() =>
      expect(writes).toContainEqual({
        url: `/playground/files/file-old?workspace_id=${WORKSPACE_ID}`,
        method: "DELETE",
        body: undefined,
      }),
    )
    await user.click(
      within(dialog).getAllByRole("button", {
        name: "Close",
      })[0] as HTMLElement,
    )
    await waitFor(() =>
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument(),
    )
    expect(
      screen.queryByRole("button", { name: "Remove notes.pdf" }),
    ).not.toBeInTheDocument()
  })
})
