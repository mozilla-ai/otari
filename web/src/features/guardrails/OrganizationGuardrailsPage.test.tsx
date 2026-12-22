import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type {
  BuiltInGuardrailCatalog,
  OrganizationGuardrail,
  OrganizationGuardrailDefinition,
} from "@/client"
import { OrganizationGuardrailsPage } from "@/features/guardrails/OrganizationGuardrailsPage"
import { API_ROOT } from "@/shared/api/client"
import { ToastProvider } from "@/shared/hooks/useToast"
import {
  organizationContext,
  organizationGuardrail,
  organizationGuardrailDefinition,
} from "@/tests/fixtures"
import {
  findRowMenuItem,
  pressRowAction,
  rowMenuItemNames,
} from "@/tests/rowMenu"

const ALPHA = "11111111-1111-1111-1111-111111111111"

const CATALOG = {
  guardrails: [
    {
      guardrail_name: "lakera_guard",
      display_name: "Lakera Guard",
      vendor: "Lakera",
      categories: ["prompt_injection", "pii"],
      create_parameters: [],
    },
  ],
} as unknown as BuiltInGuardrailCatalog

interface Call {
  url: string
  method: string
  body: unknown
}

function mockApi({
  definitions = [] as OrganizationGuardrailDefinition[],
  mandates = [] as OrganizationGuardrail[],
  role = "owner",
} = {}) {
  const calls: Call[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input)
    const method = init?.method ?? "GET"
    const body =
      typeof init?.body === "string" ? JSON.parse(init.body) : undefined
    if (url.includes("/organizations/me/guardrail-definitions")) {
      calls.push({ url, method, body })
      if (method === "GET") {
        return Response.json({ data: definitions, count: definitions.length })
      }
      return Response.json(definitions[0] ?? organizationGuardrailDefinition())
    }
    if (url.includes("/organizations/me/guardrails")) {
      calls.push({ url, method, body })
      if (method === "GET") {
        return Response.json({ data: mandates, count: mandates.length })
      }
      return Response.json(mandates[0] ?? organizationGuardrail())
    }
    if (url.includes(`${API_ROOT}/tool-settings/guardrails/catalog`)) {
      calls.push({ url, method, body })
      return Response.json(CATALOG)
    }
    if (url.includes(`${API_ROOT}/tool-settings/guardrails/profiles`)) {
      calls.push({ url, method, body })
      return Response.json({ available: false, reason: "unset", profiles: [] })
    }
    if (url.includes("/organizations/me/provider-filters")) {
      calls.push({ url, method, body })
      if (method === "PUT") {
        return Response.json({
          allowed_providers: null,
          blocked_providers: [],
          allowed_vendors: null,
          blocked_vendors: [],
          ...body,
        })
      }
      return Response.json({
        allowed_providers: null,
        blocked_providers: [],
        allowed_vendors: null,
        blocked_vendors: [],
      })
    }
    if (url.includes("/catalog/provider-filters/preview")) {
      return Response.json({
        kept_models: 65,
        total_models: 100,
        providers: [
          {
            name: "mistral",
            display_name: "Mistral",
            sources: ["hosted"],
            model_count: 35,
          },
          {
            name: "openai",
            display_name: "OpenAI",
            sources: ["hosted"],
            model_count: 65,
          },
        ],
        vendors: [],
      })
    }
    if (url.includes(`${API_ROOT}/workspaces`)) {
      return Response.json({ data: [{ id: ALPHA, name: "Alpha" }], count: 1 })
    }
    return Response.json(organizationContext({ role }))
  })
  return calls
}

function renderPage() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  render(
    <QueryClientProvider client={client}>
      <ToastProvider>
        <OrganizationGuardrailsPage />
      </ToastProvider>
    </QueryClientProvider>,
  )
}

async function rowElement(tableName: string, text: string) {
  const cell = await within(
    await screen.findByRole("grid", { name: tableName }),
  ).findByText(text)
  const found = cell.closest('[role="row"]')
  if (!(found instanceof HTMLElement)) throw new Error(`no row for ${text}`)
  return found
}

async function row(tableName: string, text: string) {
  return within(await rowElement(tableName, text))
}

const lakera = organizationGuardrailDefinition({
  id: "d1",
  name: "prod-lakera",
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe("OrganizationGuardrailsPage", () => {
  it("withholds the tables, and every guardrail and catalog read, from a member", async () => {
    const calls = mockApi({ role: "member" })
    renderPage()

    expect(
      await screen.findByText(/set by an owner or admin of the organization/),
    ).toBeInTheDocument()
    expect(screen.queryByRole("grid")).toBeNull()
    expect(calls).toEqual([])
  })

  it("lists a definition by what it is, never by its secret", async () => {
    mockApi({ definitions: [lakera] })
    renderPage()

    const definition = await row(
      "Guardrails you have configured",
      "prod-lakera",
    )
    expect(definition.getByText("Lakera Guard · Lakera")).toBeInTheDocument()
    expect(
      definition.getByText(
        "Personally identifiable information, Prompt injection",
      ),
    ).toBeInTheDocument()
    expect(definition.getByText("Api key set")).toBeInTheDocument()
    expect(definition.getByText("Active")).toBeInTheDocument()
  })

  it("says who runs each mandate, and what it does when the check cannot run", async () => {
    mockApi({
      definitions: [lakera],
      mandates: [
        organizationGuardrail({
          id: "m1",
          profile: "on-definition",
          definition_id: "d1",
          mode: "block",
          on_unavailable: "block",
        }),
        organizationGuardrail({
          id: "m2",
          profile: "on-service",
          url: "https://guardrails.example/validate",
        }),
        organizationGuardrail({ id: "m3", profile: "on-deployment" }),
      ],
    })
    renderPage()

    const onDefinition = await row("Where they run", "on-definition")
    expect(onDefinition.getByText("prod-lakera")).toBeInTheDocument()
    expect(onDefinition.getByText("Refuse the request")).toBeInTheDocument()
    expect(
      (await row("Where they run", "on-service")).getByText(
        "guardrails.example",
      ),
    ).toBeInTheDocument()
    const onDeployment = await row("Where they run", "on-deployment")
    expect(
      onDeployment.getByText("the deployment guardrails service"),
    ).toBeInTheDocument()
    // A monitoring mandate serves whatever it stored for this.
    expect(onDeployment.getByText("Serve it unchecked")).toBeInTheDocument()
  })

  it("puts the consequence of a broken definition on its mandates and in a banner", async () => {
    mockApi({
      definitions: [
        organizationGuardrailDefinition({
          id: "d1",
          name: "prod-lakera",
          build_state: "failed",
        }),
      ],
      mandates: [
        organizationGuardrail({ id: "a", profile: "a", definition_id: "d1" }),
        organizationGuardrail({ id: "b", profile: "b", definition_id: "d1" }),
      ],
    })
    renderPage()

    expect(
      await screen.findByText(
        "2 mandated guardrails are not running, so the requests they cover are being served unchecked.",
      ),
    ).toBeInTheDocument()
    expect(
      (await row("Guardrails you have configured", "prod-lakera")).getByText(
        "Not running",
      ),
    ).toBeInTheDocument()
    expect(
      (await row("Where they run", "a")).getByText("Requests served unchecked"),
    ).toBeInTheDocument()
  })

  it("says before the click that a mandated definition cannot be removed", async () => {
    mockApi({
      definitions: [lakera],
      mandates: [
        organizationGuardrail({ id: "a", profile: "pii", definition_id: "d1" }),
      ],
    })
    renderPage()

    const user = userEvent.setup()
    await pressRowAction(
      user,
      "Remove prod-lakera",
      await rowElement("Guardrails you have configured", "prod-lakera"),
    )

    expect(
      await screen.findByText(
        /prod-lakera is still mandated by pii, so it cannot be removed/,
      ),
    ).toBeInTheDocument()
  })

  it("pauses a mandate from its row, first among its actions", async () => {
    const calls = mockApi({
      mandates: [organizationGuardrail({ id: "a", profile: "pii" })],
    })
    renderPage()

    const user = userEvent.setup()
    const mandate = await rowElement("Where they run", "pii")
    // Pause first, then test, edit and remove, and no status column beside them.
    expect(await rowMenuItemNames(user, mandate)).toEqual([
      "Pause pii",
      "Test pii",
      "Edit pii",
      "Remove pii",
    ])
    expect(
      within(screen.getByRole("grid", { name: "Where they run" })).queryByRole(
        "columnheader",
        { name: "Status" },
      ),
    ).toBeNull()

    await pressRowAction(user, "Pause pii", mandate)

    await waitFor(() =>
      expect(calls.find((call) => call.method === "PATCH")?.body).toEqual({
        enabled: false,
      }),
    )
  })

  it("undoes a pause from its toast", async () => {
    const calls = mockApi({
      mandates: [organizationGuardrail({ id: "a", profile: "pii" })],
    })
    renderPage()

    const user = userEvent.setup()
    await pressRowAction(
      user,
      "Pause pii",
      await rowElement("Where they run", "pii"),
    )
    expect(await screen.findByText("Mandate paused")).toBeInTheDocument()
    await user.click(screen.getByRole("button", { name: "Undo" }))

    await waitFor(() =>
      expect(
        calls
          .filter((call) => call.method === "PATCH")
          .map((call) => call.body),
      ).toEqual([{ enabled: false }, { enabled: true }]),
    )
  })

  it("tests a configured guardrail from its row, and offers no switch", async () => {
    mockApi({ definitions: [lakera] })
    renderPage()

    const user = userEvent.setup()
    const definition = await rowElement(
      "Guardrails you have configured",
      "prod-lakera",
    )
    expect(
      within(definition).queryByRole("button", { name: /Switch/ }),
    ).toBeNull()
    expect(await rowMenuItemNames(user, definition)).toEqual([
      "Test prod-lakera",
      "Edit prod-lakera",
      "Remove prod-lakera",
    ])
    await pressRowAction(user, "Test prod-lakera", definition)

    expect(
      await screen.findByRole("heading", { name: "Test guardrail" }),
    ).toBeInTheDocument()
  })

  it("tests a mandate on your own service from its row", async () => {
    mockApi({
      definitions: [lakera],
      mandates: [
        organizationGuardrail({ id: "a", profile: "pii" }),
        organizationGuardrail({
          id: "b",
          profile: "lakera",
          definition_id: "d1",
        }),
      ],
    })
    renderPage()

    const user = userEvent.setup()
    const linked = await rowElement("Where they run", "lakera")
    // Tested from the configured guardrail's own row instead.
    expect(await findRowMenuItem(user, "Test lakera", linked)).toBeNull()

    await pressRowAction(
      user,
      "Test pii",
      await rowElement("Where they run", "pii"),
    )

    expect(
      await screen.findByRole("heading", { name: "Test guardrail" }),
    ).toBeInTheDocument()
    expect(screen.getByRole("dialog")).toHaveTextContent("Runs pii over")
  })

  it("says what removing a blocking mandate serves", async () => {
    mockApi({
      mandates: [
        organizationGuardrail({ id: "a", profile: "pii", mode: "block" }),
      ],
    })
    renderPage()

    await pressRowAction(
      userEvent.setup(),
      "Remove pii",
      await rowElement("Where they run", "pii"),
    )

    expect(
      await screen.findByText(/Requests it would have blocked are served/),
    ).toBeInTheDocument()
  })

  it("opens a mandate for editing in the mandate dialog", async () => {
    mockApi({
      mandates: [organizationGuardrail({ id: "a", profile: "pii" })],
    })
    renderPage()

    await pressRowAction(
      userEvent.setup(),
      "Edit pii",
      await rowElement("Where they run", "pii"),
    )

    expect(
      await within(await screen.findByRole("dialog")).findByRole("button", {
        name: "Save mandate",
      }),
    ).toBeInTheDocument()
  })

  it("shows model and provider access above the guardrails and saves a blocked provider", async () => {
    const calls = mockApi()
    const user = userEvent.setup()
    renderPage()

    expect(
      await screen.findByRole("heading", { name: "Model & provider access" }),
    ).toBeInTheDocument()
    const access = screen.getByRole("heading", {
      name: "Model & provider access",
    })
    const configured = await screen.findByRole("heading", {
      name: "Guardrails you have configured",
    })
    expect(
      access.compareDocumentPosition(configured) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()

    await user.click(
      await screen.findByRole("button", { name: "Add blocked providers" }),
    )
    const dialog = await screen.findByRole("dialog")
    await user.click(
      await within(dialog).findByRole("checkbox", { name: "Mistral AI" }),
    )
    const save = await within(dialog).findByRole("button", {
      name: "Save 1 provider",
    })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    await waitFor(() =>
      expect(
        calls.filter((call) => call.method === "PUT").map((call) => call.body),
      ).toEqual([
        {
          allowed_providers: null,
          allowed_vendors: null,
          blocked_providers: ["mistral"],
          blocked_vendors: [],
        },
      ]),
    )
  })
})
