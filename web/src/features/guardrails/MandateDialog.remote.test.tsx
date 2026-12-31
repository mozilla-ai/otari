import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  GuardrailCatalog,
  GuardrailParameterSpec,
  OrganizationGuardrail,
  Workspace,
} from "@/client"
import { MandateDialog } from "@/features/guardrails/MandateDialog"
import { organizationGuardrail } from "@/tests/fixtures"
import { pickOption, selectTrigger } from "@/tests/select"

// The mandate dialog on its "your own guardrails service" branch, which is the
// form the organization card carried before the page replaced it. These are
// that card's assertions, kept against the component that now owns them.

const ALPHA = "11111111-1111-1111-1111-111111111111"
const BETA = "22222222-2222-2222-2222-222222222222"
const WORKSPACES = [
  { id: ALPHA, name: "Alpha" },
  { id: BETA, name: "Beta" },
] as Workspace[]

// What the operator's guardrails service answered with, joined to the parameter
// schema of the any-guardrail class each profile is built from.
const CATALOG: GuardrailCatalog = {
  available: true,
  reason: null,
  profiles: [
    {
      profile: "house-policy",
      guardrail: "any_llm",
      model_id: null,
      parameters_known: true,
      parameters: [
        {
          name: "policy",
          type: "string",
          required: true,
          secret: false,
          storable: true,
          description: "Natural-language policy to validate against.",
        },
        {
          name: "threshold",
          type: "number",
          required: false,
          secret: false,
          storable: true,
          default: 0.5,
        },
        {
          name: "prompt_version",
          type: "enum",
          required: false,
          secret: false,
          storable: true,
          choices: ["v1", "v2"],
        },
      ],
    },
    {
      profile: "prompt-injection",
      guardrail: "injec_guard",
      model_id: "leolee99/InjecGuard",
      parameters_known: true,
      parameters: [],
    },
  ],
}

// Two profiles of one class differing only in the model they pin, so nothing
// but the name separates them.
const TWIN_PARAMETERS: GuardrailParameterSpec[] = [
  {
    name: "policy",
    type: "string",
    required: true,
    secret: false,
    storable: true,
  },
]
const TWIN_CATALOG: GuardrailCatalog = {
  available: true,
  reason: null,
  profiles: [
    {
      profile: "house-policy-fast",
      guardrail: "any_llm",
      model_id: "openai/gpt-4o-mini",
      parameters_known: true,
      parameters: TWIN_PARAMETERS,
    },
    {
      profile: "house-policy-strict",
      guardrail: "any_llm",
      model_id: "openai/gpt-4o",
      parameters_known: true,
      parameters: TWIN_PARAMETERS,
    },
  ],
}

function mockApi() {
  const calls: { method: string; body: unknown }[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (_input, init) => {
    calls.push({
      method: init?.method ?? "GET",
      body: typeof init?.body === "string" ? JSON.parse(init.body) : undefined,
    })
    return Response.json(organizationGuardrail())
  })
  return calls
}

function renderDialog({
  mandate,
  catalog = CATALOG,
  isCatalogPending = false,
}: {
  mandate?: OrganizationGuardrail
  catalog?: GuardrailCatalog
  isCatalogPending?: boolean
} = {}) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const onSaved = vi.fn()
  render(
    <QueryClientProvider client={client}>
      <MandateDialog
        isOpen
        onClose={() => {}}
        mandate={mandate}
        // None, so a new mandate opens on "your own guardrails service".
        definitions={[]}
        isDefinitionsSettled
        builtInCatalog={{ guardrails: [] }}
        remoteCatalog={catalog}
        isRemoteCatalogPending={isCatalogPending}
        workspaces={WORKSPACES}
        onSetUpDefinition={() => {}}
        onSaved={onSaved}
      />
    </QueryClientProvider>,
  )
  return onSaved
}

function dialog() {
  return within(screen.getByRole("dialog"))
}

function sent(calls: { method: string; body: unknown }[], method: string) {
  return calls.find((call) => call.method === method)?.body as
    | Record<string, unknown>
    | undefined
}

const submitLabel = (mandate?: OrganizationGuardrail) =>
  mandate ? "Save mandate" : "Mandate a guardrail"

async function submit(mandate?: OrganizationGuardrail) {
  await userEvent.click(
    dialog().getByRole("button", { name: submitLabel(mandate) }),
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("MandateDialog, creating one on your own service", () => {
  it("mandates a profile named by hand, sending no endpoint or credential", async () => {
    const calls = mockApi()
    const onSaved = renderDialog()

    await userEvent.click(
      dialog().getByRole("button", { name: "Name a profile by hand" }),
    )
    await userEvent.type(dialog().getByLabelText("Guardrail profile"), "pii")
    await submit()

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "POST")).toMatchObject({
      profile: "pii",
      mode: "monitor",
      url: null,
      credential: null,
      applies_to_all_workspaces: false,
      workspace_ids: [],
    })
  })

  it("sends what the guardrail checks", async () => {
    const calls = mockApi()
    const onSaved = renderDialog()
    const user = userEvent.setup()

    await user.click(
      dialog().getByRole("button", { name: "Name a profile by hand" }),
    )
    await user.type(dialog().getByLabelText("Guardrail profile"), "pii")
    await user.click(dialog().getByRole("checkbox", { name: "Tool results" }))
    await user.click(dialog().getByRole("checkbox", { name: "Answers" }))
    await pickOption(user, "Mode", "Block")
    await submit()

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "POST")).toMatchObject({
      profile: "pii",
      mode: "block",
      on: ["input", "tool_results", "output"],
    })
  })

  it("keeps a guardrail checking at least one thing", () => {
    renderDialog()

    expect(
      dialog().getByRole("checkbox", { name: "User input" }),
    ).toBeDisabled()
  })

  it("offers no profile to pick until the guardrails service has answered", () => {
    renderDialog({ isCatalogPending: true })

    // The picker throughout, never a text box that turns into one.
    const waiting = selectTrigger("Guardrail profile")
    expect(waiting).toBeDisabled()
    expect(waiting).toHaveAccessibleDescription(
      /Reading the guardrails service/,
    )
    expect(
      dialog().queryByRole("button", { name: "Name a profile by hand" }),
    ).toBeNull()
  })

  it("writes the chosen profile's typed parameters into validate_kwargs", async () => {
    const calls = mockApi()
    const onSaved = renderDialog()
    const user = userEvent.setup()

    await pickOption(user, "Guardrail profile", "house-policy")
    await user.type(
      await dialog().findByLabelText("Policy"),
      "No personal data.",
    )
    await user.type(dialog().getByLabelText("Threshold"), "0.8")
    await pickOption(user, "Prompt version", "v2")
    await submit()

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "POST")).toMatchObject({
      profile: "house-policy",
      // Coerced back to its JSON-native type, not left as the typed string.
      validate_kwargs: {
        policy: "No personal data.",
        threshold: 0.8,
        prompt_version: "v2",
      },
    })
  })

  it("refuses a mandate whose guardrail needs a parameter it has not got", async () => {
    const calls = mockApi()
    renderDialog()
    const user = userEvent.setup()

    await pickOption(user, "Guardrail profile", "house-policy")
    await submit()

    expect(
      await screen.findByText("This guardrail needs a value here."),
    ).toBeInTheDocument()
    expect(calls).toEqual([])
  })

  it("omits a parameter left blank, so the profile's own default still applies", async () => {
    const calls = mockApi()
    const onSaved = renderDialog()
    const user = userEvent.setup()

    await pickOption(user, "Guardrail profile", "house-policy")
    await user.type(
      await dialog().findByLabelText("Policy"),
      "No personal data.",
    )
    await submit()

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "POST")?.validate_kwargs).toEqual({
      policy: "No personal data.",
    })
  })

  it("falls back to naming a profile by hand, and says why, when the service cannot be listed", async () => {
    const calls = mockApi()
    const onSaved = renderDialog({
      catalog: {
        available: false,
        reason: "The guardrails service could not be reached.",
        profiles: [],
      },
    })

    expect(
      dialog().getByText("The guardrails service could not be reached."),
    ).toBeInTheDocument()
    await userEvent.type(dialog().getByLabelText("Guardrail profile"), "pii")
    await submit()

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "POST")).toMatchObject({ profile: "pii" })
  })

  it("clears a typed parameter when the picker moves to a profile with the same schema", async () => {
    renderDialog({ catalog: TWIN_CATALOG })
    const user = userEvent.setup()

    await pickOption(user, "Guardrail profile", "house-policy-fast")
    await user.type(
      await dialog().findByLabelText("Policy"),
      "No personal data.",
    )
    await pickOption(user, "Guardrail profile", "house-policy-strict")

    await waitFor(() =>
      expect(dialog().getByLabelText("Policy")).toHaveValue(""),
    )
  })

  it("keeps what is filled in while a profile the catalog does not describe is typed", async () => {
    renderDialog()
    const user = userEvent.setup()

    await user.click(
      dialog().getByRole("button", { name: "Name a profile by hand" }),
    )
    await user.click(
      dialog().getByRole("button", {
        name: /Other parameters for the new guardrail/,
      }),
    )
    await user.type(
      dialog().getByLabelText("Parameters (JSON)"),
      '{{"threshold": 0.8}',
    )
    await user.type(dialog().getByLabelText("Guardrail profile"), "pii")

    expect(dialog().getByLabelText("Parameters (JSON)")).toHaveValue(
      '{"threshold": 0.8}',
    )
  })

  it("shows a stored profile the catalog does not list, and saves a change of mode with it", async () => {
    // A profile can be named by hand, or live on the entry's own endpoint, so
    // the list not having it says nothing about the entry.
    const calls = mockApi()
    const mandate = organizationGuardrail({
      profile: "by-hand",
      mode: "monitor",
    })
    const onSaved = renderDialog({ mandate })
    const user = userEvent.setup()

    expect(selectTrigger("Guardrail profile")).toHaveTextContent("by-hand")
    await pickOption(user, "Mode", "Block")
    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    const body = sent(calls, "PATCH")
    expect(body?.mode).toBe("block")
    expect(body).not.toHaveProperty("profile")
  })

  it("names each workspace box inside a group named for the guardrail", async () => {
    // A named group rather than a per-box aria-label: the box keeps the
    // workspace name a reader sees, and the group says whose it is.
    renderDialog({
      mandate: organizationGuardrail({
        profile: "pii",
        workspace_ids: [ALPHA],
      }),
    })

    const group = dialog().getByRole("group", { name: "pii" })
    expect(within(group).getByLabelText("Alpha")).toBeChecked()
    expect(within(group).getByLabelText("Beta")).not.toBeChecked()
  })
})

describe("MandateDialog, editing one on your own service", () => {
  it("never renders a stored credential back", () => {
    renderDialog({ mandate: organizationGuardrail({ has_credential: true }) })

    const field = dialog().getByLabelText("Credential")
    expect(field).toHaveValue("")
    expect(field).toHaveAttribute("placeholder", "stored; blank keeps it")
  })

  it("omits the credential, and the workspace list, from a save that did not touch them", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail({
      has_credential: true,
      applies_to_all_workspaces: true,
    })
    const onSaved = renderDialog({ mandate })

    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    const body = sent(calls, "PATCH")
    expect(body).not.toHaveProperty("credential")
    // The server refuses a list beside "every workspace".
    expect(body).not.toHaveProperty("workspace_ids")
  })

  it("sends the chosen workspaces when the mandate does not apply to all of them", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail({ workspace_ids: [ALPHA] })
    const onSaved = renderDialog({ mandate })

    await userEvent.click(
      within(
        dialog().getByRole("group", { name: "prompt-injection" }),
      ).getByLabelText("Beta"),
    )
    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "PATCH")).toMatchObject({
      applies_to_all_workspaces: false,
      workspace_ids: [ALPHA, BETA],
    })
  })

  it("rewrites the endpoint in place, and clears it with an empty box", async () => {
    // Three states on the wire: omitted leaves it, "" clears it, a value
    // replaces it.
    const calls = mockApi()
    const mandate = organizationGuardrail({
      url: "https://guardrails.example/validate",
    })
    const onSaved = renderDialog({ mandate })

    await userEvent.clear(dialog().getByLabelText("Endpoint"))
    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "PATCH")?.url).toBe("")
  })

  it("clears the stored credential, and says so, when the endpoint changes", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail({
      url: "https://guardrails.example/v1",
      has_credential: true,
    })
    const onSaved = renderDialog({ mandate })

    expect(dialog().queryByText(/clears the stored credential/)).toBeNull()
    // A new path on the same host counts: a shared host routes paths to
    // different tenants.
    const endpoint = dialog().getByLabelText("Endpoint")
    await userEvent.clear(endpoint)
    await userEvent.type(endpoint, "https://guardrails.example/v2")
    expect(dialog().getByText(/clears the stored credential/)).toBeVisible()

    await userEvent.clear(endpoint)
    await userEvent.type(endpoint, "https://elsewhere.example/v1")
    expect(dialog().getByText(/clears the stored credential/)).toBeVisible()
    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "PATCH")).toMatchObject({
      url: "https://elsewhere.example/v1",
      credential: "",
    })
  })

  it("sends a credential typed for the new host when the endpoint moves", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail({
      url: "https://guardrails.example/v1",
      has_credential: true,
    })
    const onSaved = renderDialog({ mandate })

    const endpoint = dialog().getByLabelText("Endpoint")
    await userEvent.clear(endpoint)
    await userEvent.type(endpoint, "https://elsewhere.example/v1")
    await userEvent.type(dialog().getByLabelText("Credential"), "fresh")
    expect(dialog().queryByText(/clears the stored credential/)).toBeNull()
    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "PATCH")).toMatchObject({
      url: "https://elsewhere.example/v1",
      credential: "fresh",
    })
  })

  it("holds a new endpoint until stored secret parameters are entered again", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail({
      url: "https://guardrails.example/v1",
      validate_kwargs: { api_key: "***" },
    })
    renderDialog({ mandate })
    const save = dialog().getByRole("button", { name: submitLabel(mandate) })

    const endpoint = dialog().getByLabelText("Endpoint")
    await userEvent.clear(endpoint)
    await userEvent.type(endpoint, "https://elsewhere.example/v1")
    expect(dialog().getByText(/stored secret parameters/)).toBeVisible()
    expect(save).toBeDisabled()

    await userEvent.clear(endpoint)
    await userEvent.type(endpoint, "https://guardrails.example/v1")
    expect(dialog().queryByText(/stored secret parameters/)).toBeNull()
    expect(save).toBeEnabled()
    expect(calls.filter((call) => call.method === "PATCH")).toHaveLength(0)
  })

  it("holds an address added beside a stored secret parameter until it is entered again", async () => {
    // The service may dial an address among the parameters (an `api_base`),
    // and the gateway does not send a restored secret beside a new one.
    const calls = mockApi()
    const mandate = organizationGuardrail({
      url: "https://guardrails.example/v1",
      validate_kwargs: { api_key: "***" },
    })
    renderDialog({ mandate })
    const save = dialog().getByRole("button", { name: submitLabel(mandate) })
    const raw = dialog().getByLabelText("Parameters (JSON)")

    await userEvent.clear(raw)
    await userEvent.paste(
      '{"api_key": "***", "api_base": "https://elsewhere.example/v1"}',
    )
    expect(dialog().getByText(/stored secret parameters/)).toBeVisible()
    expect(save).toBeDisabled()

    await userEvent.clear(raw)
    await userEvent.paste(
      '{"api_key": "typed", "api_base": "https://elsewhere.example/v1"}',
    )
    expect(dialog().queryByText(/stored secret parameters/)).toBeNull()
    expect(save).toBeEnabled()
    expect(calls.filter((call) => call.method === "PATCH")).toHaveLength(0)
  })

  it("keeps a stored secret parameter while only a number beside it changes", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail({
      profile: "house-policy",
      url: "https://guardrails.example/v1",
      validate_kwargs: {
        policy: "Stored policy.",
        threshold: 0.5,
        api_key: "***",
      },
    })
    const onSaved = renderDialog({ mandate })
    const save = dialog().getByRole("button", { name: submitLabel(mandate) })

    await userEvent.clear(dialog().getByLabelText("Threshold"))
    await userEvent.type(dialog().getByLabelText("Threshold"), "0.9")
    expect(dialog().queryByText(/stored secret parameters/)).toBeNull()

    // Text beside it can name where the service sends it, so that does not.
    await userEvent.type(dialog().getByLabelText("Policy"), " Reworded.")
    expect(dialog().getByText(/stored secret parameters/)).toBeVisible()
    expect(save).toBeDisabled()

    await userEvent.clear(dialog().getByLabelText("Policy"))
    await userEvent.type(dialog().getByLabelText("Policy"), "Stored policy.")
    await submit(mandate)
    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "PATCH")?.validate_kwargs).toEqual({
      policy: "Stored policy.",
      threshold: 0.9,
      api_key: "***",
    })
  })

  it("saves an untouched form beside a stored secret parameter, sending no parameters", async () => {
    // The form leaves a blank optional parameter out and gives each one its
    // type, so a stored null, or a number stored as text, would otherwise read
    // as a change beside the secret and hold the save.
    const calls = mockApi()
    const mandate = organizationGuardrail({
      profile: "house-policy",
      url: "https://guardrails.example/v1",
      mode: "monitor",
      validate_kwargs: {
        policy: "Stored policy.",
        threshold: "0.5",
        prompt_version: null,
        api_key: "***",
      },
    })
    const onSaved = renderDialog({ mandate })

    await userEvent.click(dialog().getByRole("button", { name: /Mode$/ }))
    await userEvent.click(screen.getByRole("option", { name: "Block" }))
    expect(dialog().queryByText(/stored secret parameters/)).toBeNull()
    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    const body = sent(calls, "PATCH")
    expect(body?.mode).toBe("block")
    expect(body).not.toHaveProperty("validate_kwargs")
  })

  it("renders a stored parameter into its typed field", () => {
    renderDialog({
      mandate: organizationGuardrail({
        profile: "house-policy",
        validate_kwargs: { policy: "Stored policy." },
      }),
    })

    expect(dialog().getByLabelText("Policy")).toHaveValue("Stored policy.")
  })

  it("round-trips a stored parameter the catalog does not describe", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail({
      profile: "house-policy",
      validate_kwargs: { policy: "Stored policy.", unmapped: [1, 2] },
    })
    const onSaved = renderDialog({ mandate })

    // The raw editor opens on its own when it holds something.
    expect(dialog().getByLabelText("Parameters (JSON)")).toHaveValue(
      JSON.stringify({ unmapped: [1, 2] }, null, 2),
    )
    // Untouched, nothing is sent, so all of it stays as stored; an edit of one
    // parameter sends the rest back with it.
    await userEvent.type(dialog().getByLabelText("Policy"), " Reworded.")
    await submit(mandate)

    await waitFor(() => expect(onSaved).toHaveBeenCalled())
    expect(sent(calls, "PATCH")).toMatchObject({
      validate_kwargs: { policy: "Stored policy. Reworded.", unmapped: [1, 2] },
    })
  })

  it("refuses a save whose raw parameters are not JSON", async () => {
    const calls = mockApi()
    const mandate = organizationGuardrail()
    renderDialog({ mandate })

    await userEvent.click(
      dialog().getByRole("button", {
        name: /Other parameters for prompt-injection/,
      }),
    )
    await userEvent.type(
      dialog().getByLabelText("Parameters (JSON)"),
      "not json",
    )
    await submit(mandate)

    expect(await screen.findByText("Not valid JSON.")).toBeInTheDocument()
    expect(calls).toEqual([])
  })

  it("reopens the raw parameters, with the error, when a save is refused over them", async () => {
    // Collapsed, the error is in a panel nobody can see, so the button would
    // look like it did nothing.
    const calls = mockApi()
    const mandate = organizationGuardrail()
    renderDialog({ mandate })
    const user = userEvent.setup()
    const toggle = dialog().getByRole("button", {
      name: /Other parameters for prompt-injection/,
    })

    await user.click(toggle)
    await user.type(dialog().getByLabelText("Parameters (JSON)"), "not json")
    await user.click(toggle)
    expect(toggle).toHaveAttribute("aria-expanded", "false")
    await submit(mandate)

    expect(await screen.findByText("Not valid JSON.")).toBeVisible()
    expect(toggle).toHaveAttribute("aria-expanded", "true")
    expect(calls).toEqual([])
  })
})
