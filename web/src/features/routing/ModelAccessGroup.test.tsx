import { screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { PolicyDetailPage } from "@/features/routing/PolicyDetailPage"
import { API_ROOT } from "@/shared/api/client"
import type { ModelAccessResponse } from "@/shared/api/modelAccess"
import { organizationContext } from "@/tests/fixtures"
import {
  ADMIN_WORKSPACE,
  adminContext,
  CHAIN,
  mockApi,
  policy,
  renderInWorkspace,
  renderPage,
} from "@/tests/routing"

afterEach(() => {
  vi.restoreAllMocks()
})

const MAIN = "openai:gpt-5-mini"
const BACKUP = "anthropic:claude-haiku-4-5"
const MAIN_LABEL = "gpt-5-mini · OpenAI"
const BACKUP_LABEL = "claude-haiku-4-5 · Anthropic"

const OPEN: ModelAccessResponse = {
  models: [
    { selector: MAIN, access: "direct", allowed_policies: [] },
    { selector: BACKUP, access: "direct", allowed_policies: [] },
  ],
}

const RESERVED: ModelAccessResponse = {
  models: [
    {
      selector: MAIN,
      access: "policy_only",
      allowed_policies: ["fast"],
    },
    { selector: BACKUP, access: "direct", allowed_policies: [] },
  ],
}

function renderAsAdmin(
  access = OPEN,
  extra: Parameters<typeof mockApi>[3] = {},
) {
  const mocked = mockApi([], null, [], {
    context: adminContext(),
    memberPolicies: [policy("fast", CHAIN, { workspace_id: ADMIN_WORKSPACE })],
    modelAccess: access,
    ...extra,
  })
  renderInWorkspace(<PolicyDetailPage name="fast" />, "/routing/fast")
  return mocked
}

async function group() {
  return within(await screen.findByRole("region", { name: "Model access" }))
}

function accessCalls(calls: { url: string; method: string; body: unknown }[]) {
  return calls.filter((call) => call.url.includes("/model-access"))
}

describe("Model access", () => {
  it("lists the policy's models with what the workspace stored, on the tenant surface", async () => {
    const { calls } = renderAsAdmin(RESERVED)

    const access = await group()
    const main = await access.findByRole("radiogroup", {
      name: `Access to ${MAIN_LABEL}`,
    })
    expect(
      within(main).getByRole("radio", { name: "Policy only" }),
    ).toBeChecked()
    const backup = access.getByRole("radiogroup", {
      name: `Access to ${BACKUP_LABEL}`,
    })
    expect(within(backup).getByRole("radio", { name: "Direct" })).toBeChecked()
    expect(
      access.getByText(/Main model · Only through fast/),
    ).toBeInTheDocument()
    expect(
      access.getByText(/Backup 1 · Callers can send it by name/),
    ).toBeInTheDocument()

    expect(accessCalls(calls)[0].url).toBe(
      `${API_ROOT}/organizations/me/routing-policies/fast/model-access?workspace_id=${ADMIN_WORKSPACE}`,
    )
    // Nothing is claimed that nothing measured.
    expect(access.queryByText(/\d+ (clients|keys|requests)/)).toBeNull()
    expect(
      access.getByRole("button", { name: "Save model access" }),
    ).toBeDisabled()
  })

  it("names the other policies that may reach a reserved model", async () => {
    renderAsAdmin({
      models: [
        {
          selector: MAIN,
          access: "policy_only",
          allowed_policies: ["fast", "cheap"],
        },
        { selector: BACKUP, access: "direct", allowed_policies: [] },
      ],
    })

    const access = await group()
    expect(
      await access.findByText(/Only through fast, cheap/),
    ).toBeInTheDocument()
  })

  it("asks before it starts refusing a model, then sends the changed rule", async () => {
    const user = userEvent.setup()
    const { calls } = renderAsAdmin(OPEN)

    const access = await group()
    const main = await access.findByRole("radiogroup", {
      name: `Access to ${MAIN_LABEL}`,
    })
    await user.click(within(main).getByRole("radio", { name: "Policy only" }))

    expect(access.getByText("Unsaved changes")).toBeInTheDocument()
    expect(access.getByText(/gets a 403/)).toHaveTextContent(
      "a client that sends gpt-5-mini · OpenAI by name gets a 403",
    )
    await user.click(access.getByRole("button", { name: "Save model access" }))

    // Nothing is sent until the admin has read what it will do.
    expect(
      accessCalls(calls).filter((call) => call.method === "PUT"),
    ).toHaveLength(0)
    const dialog = within(await screen.findByRole("alertdialog"))
    expect(dialog.getByText(/model_policy_only/)).toBeInTheDocument()
    await user.click(
      dialog.getByRole("button", { name: "Restrict direct access" }),
    )

    await waitFor(() =>
      expect(
        accessCalls(calls).filter((call) => call.method === "PUT"),
      ).toHaveLength(1),
    )
    const put = accessCalls(calls).find((call) => call.method === "PUT")
    expect(put?.url).toBe(
      `${API_ROOT}/organizations/me/routing-policies/fast/model-access?workspace_id=${ADMIN_WORKSPACE}`,
    )
    expect(put?.body).toEqual({
      models: [{ selector: MAIN, access: "policy_only" }],
    })
    expect(await access.findByText(/Model access saved/)).toBeInTheDocument()
    expect(access.queryByText("Unsaved changes")).toBeNull()
    expect(
      within(
        access.getByRole("radiogroup", { name: `Access to ${MAIN_LABEL}` }),
      ).getByRole("radio", { name: "Policy only" }),
    ).toBeChecked()
  })

  it("grants access to a shared reservation only when the admin chooses it", async () => {
    const user = userEvent.setup()
    const { calls } = renderAsAdmin({
      models: [
        { selector: MAIN, access: "policy_only", allowed_policies: ["cheap"] },
        { selector: BACKUP, access: "direct", allowed_policies: [] },
      ],
    })

    const access = await group()
    expect(await access.findByText(/Only through cheap/)).toBeInTheDocument()
    expect(
      access.getByRole("button", { name: "Save model access" }),
    ).toBeDisabled()
    await user.click(access.getByRole("button", { name: /Allow through fast/ }))
    await user.click(access.getByRole("button", { name: "Save model access" }))

    await waitFor(() =>
      expect(
        accessCalls(calls).find((call) => call.method === "PUT")?.body,
      ).toEqual({
        models: [{ selector: MAIN, access: "policy_only" }],
      }),
    )
    expect(
      await access.findByText(/Only through fast, cheap/),
    ).toBeInTheDocument()
  })

  it("sends nothing when the admin backs out of the warning", async () => {
    const user = userEvent.setup()
    const { calls } = renderAsAdmin(OPEN)

    const access = await group()
    await user.click(
      within(
        await access.findByRole("radiogroup", {
          name: `Access to ${MAIN_LABEL}`,
        }),
      ).getByRole("radio", { name: "Policy only" }),
    )
    await user.click(access.getByRole("button", { name: "Save model access" }))
    const dialog = within(await screen.findByRole("alertdialog"))
    await user.click(dialog.getByRole("button", { name: "Cancel" }))

    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull())
    expect(
      accessCalls(calls).filter((call) => call.method === "PUT"),
    ).toHaveLength(0)
    expect(access.getByText("Unsaved changes")).toBeInTheDocument()
  })

  it("restores direct access without a warning, since nobody is refused by it", async () => {
    const user = userEvent.setup()
    const { calls } = renderAsAdmin(RESERVED)

    const access = await group()
    await user.click(
      within(
        await access.findByRole("radiogroup", {
          name: `Access to ${MAIN_LABEL}`,
        }),
      ).getByRole("radio", { name: "Direct" }),
    )
    expect(
      access.getByText(/can send gpt-5-mini · OpenAI by name again/),
    ).toBeInTheDocument()
    await user.click(access.getByRole("button", { name: "Save model access" }))

    await waitFor(() =>
      expect(
        accessCalls(calls).filter((call) => call.method === "PUT"),
      ).toHaveLength(1),
    )
    expect(screen.queryByRole("alertdialog")).toBeNull()
    expect(
      accessCalls(calls).find((call) => call.method === "PUT")?.body,
    ).toEqual({
      models: [{ selector: MAIN, access: "direct" }],
    })
  })

  it("reads a change flipped back as no change", async () => {
    const user = userEvent.setup()
    renderAsAdmin(OPEN)

    const access = await group()
    const main = await access.findByRole("radiogroup", {
      name: `Access to ${MAIN_LABEL}`,
    })
    await user.click(within(main).getByRole("radio", { name: "Policy only" }))
    await user.click(within(main).getByRole("radio", { name: "Direct" }))

    expect(access.queryByText("Unsaved changes")).toBeNull()
    expect(
      access.getByRole("button", { name: "Save model access" }),
    ).toBeDisabled()
  })

  it("keeps the draft and says why when the save is refused", async () => {
    const user = userEvent.setup()
    renderAsAdmin(OPEN, {
      modelAccessWriteError: { status: 403, detail: "Workspace admins only." },
    })

    const access = await group()
    await user.click(
      within(
        await access.findByRole("radiogroup", {
          name: `Access to ${MAIN_LABEL}`,
        }),
      ).getByRole("radio", { name: "Policy only" }),
    )
    await user.click(access.getByRole("button", { name: "Save model access" }))
    await user.click(
      within(await screen.findByRole("alertdialog")).getByRole("button", {
        name: "Restrict direct access",
      }),
    )

    expect(
      (await screen.findAllByText("Workspace admins only.")).length,
    ).toBeGreaterThan(0)
    expect(access.queryByText(/Model access saved/)).toBeNull()
    expect(access.getByText("Unsaved changes")).toBeInTheDocument()
  })

  it("offers no save, and a retry, when the stored rules cannot be read", async () => {
    renderAsAdmin(OPEN, {
      modelAccessReadError: { status: 500, detail: "Rules are unavailable." },
    })

    const access = await group()
    expect(
      await access.findByText("Rules are unavailable."),
    ).toBeInTheDocument()
    expect(
      access.getByRole("button", { name: "Try again" }),
    ).toBeInTheDocument()
    // A failed read is never an empty restriction set to edit from.
    expect(access.queryByRole("radiogroup")).toBeNull()
    expect(
      access.getByRole("button", { name: "Save model access" }),
    ).toBeDisabled()
  })

  it("holds the rows behind a loading state, not an empty list", async () => {
    mockApi([], null, [], {
      context: adminContext(),
      memberPolicies: [
        policy("fast", CHAIN, { workspace_id: ADMIN_WORKSPACE }),
      ],
      modelAccess: OPEN,
    })
    renderInWorkspace(<PolicyDetailPage name="fast" />, "/routing/fast")

    expect(await screen.findByText("Loading model access…")).toBeInTheDocument()
    const access = await group()
    expect(await access.findAllByRole("radiogroup")).toHaveLength(2)
  })

  it("keeps a reserved model the policy no longer names, so releasing it is a deliberate act", async () => {
    const user = userEvent.setup()
    const { calls } = renderAsAdmin({
      models: [
        ...OPEN.models,
        {
          selector: "openai:gpt-5",
          access: "policy_only",
          allowed_policies: ["fast"],
        },
      ],
    })

    const access = await group()
    expect(
      await access.findByText(
        /No longer in this policy · No policy can reach it/,
      ),
    ).toBeInTheDocument()
    await user.click(
      within(
        access.getByRole("radiogroup", { name: "Access to gpt-5 · OpenAI" }),
      ).getByRole("radio", { name: "Direct" }),
    )
    await user.click(access.getByRole("button", { name: "Save model access" }))

    await waitFor(() =>
      expect(
        accessCalls(calls).filter((call) => call.method === "PUT"),
      ).toHaveLength(1),
    )
    expect(
      accessCalls(calls).find((call) => call.method === "PUT")?.body,
    ).toEqual({
      models: [{ selector: "openai:gpt-5", access: "direct" }],
    })
  })

  it("is reached through the deployment-wide surface by an operator", async () => {
    const { calls } = mockApi([policy("fast", CHAIN)], null, [], {
      modelAccess: OPEN,
    })
    renderPage(<PolicyDetailPage name="fast" />, "/routing/fast")

    await group()
    await waitFor(() => expect(accessCalls(calls).length).toBeGreaterThan(0))
    expect(accessCalls(calls)[0].url).toBe(
      `${API_ROOT}/routing/policies/fast/model-access`,
    )
  })

  it("names the policy's own workspace on an operator's request", async () => {
    const { calls } = mockApi(
      [policy("fast", CHAIN, { workspace_id: ADMIN_WORKSPACE })],
      null,
      [],
      { modelAccess: OPEN },
    )
    renderPage(<PolicyDetailPage name="fast" />, "/routing/fast")

    await group()
    await waitFor(() => expect(accessCalls(calls).length).toBeGreaterThan(0))
    expect(accessCalls(calls)[0].url).toBe(
      `${API_ROOT}/routing/policies/fast/model-access?workspace_id=${ADMIN_WORKSPACE}`,
    )
  })

  it("is not offered to a member who cannot edit the policy", async () => {
    const { calls } = mockApi([], null, [], {
      context: organizationContext({
        deployment_operator: false,
        role: "member",
        workspace_memberships: [
          { workspace_id: ADMIN_WORKSPACE, name: "Alpha one", role: "member" },
        ],
      }),
      memberPolicies: [
        policy("fast", CHAIN, { workspace_id: ADMIN_WORKSPACE }),
      ],
      modelAccess: OPEN,
    })
    renderInWorkspace(<PolicyDetailPage name="fast" />, "/routing/fast")

    await screen.findByText(/admins manage this policy/)
    expect(screen.queryByRole("region", { name: "Model access" })).toBeNull()
    expect(accessCalls(calls)).toHaveLength(0)
  })

  it("is not offered for a policy set in config.yml, an alias or a user's own policy", async () => {
    const { calls } = mockApi(
      [
        policy("from-file", CHAIN, { source: "config" }),
        policy("theirs", CHAIN, { user_id: "alice" }),
      ],
      null,
      [{ name: "short", target: MAIN, source: "stored", user_id: null }],
      { modelAccess: OPEN },
    )
    const config = renderPage(
      <PolicyDetailPage name="from-file" />,
      "/routing/from-file",
    )
    await screen.findByRole("heading", { name: "from-file" })
    expect(screen.queryByRole("region", { name: "Model access" })).toBeNull()
    config.unmount()

    const alias = renderPage(
      <PolicyDetailPage name="short" />,
      "/routing/short",
    )
    await screen.findByRole("heading", { name: "short" })
    expect(screen.queryByRole("region", { name: "Model access" })).toBeNull()
    alias.unmount()

    renderPage(<PolicyDetailPage name="theirs" />, "/routing/theirs?user=alice")
    await screen.findByRole("heading", { name: "theirs" })
    expect(screen.queryByRole("region", { name: "Model access" })).toBeNull()
    expect(accessCalls(calls)).toHaveLength(0)
  })
})

describe("Main selection copy", () => {
  it("no longer says callers never see the main model", async () => {
    renderAsAdmin(OPEN)

    expect(
      await screen.findByText(/unless it is reserved under Model access/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/never see it/)).toBeNull()
  })
})
