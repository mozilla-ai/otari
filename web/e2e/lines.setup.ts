import { type Page, test } from "@playwright/test"
import { API_ROOT } from "@/shared/api/client"
import { authHeaders, expectOk } from "./helpers"
import { LINES } from "./lines"

async function create(page: Page, path: string, data: unknown) {
  const response = await page.request.post(`${API_ROOT}${path}`, {
    headers: authHeaders,
    data,
  })
  // A warm database already holds it.
  if (response.status() === 409) return undefined
  await expectOk(response, `create ${path}`)
  return (await response.json()) as Record<string, string>
}

async function rows<T>(page: Page, path: string): Promise<T[]> {
  const response = await page.request.get(`${API_ROOT}${path}`, {
    headers: authHeaders,
  })
  await expectOk(response, `read ${path}`)
  const body = (await response.json()) as T[] | { data: T[] }
  return Array.isArray(body) ? body : body.data
}

// The seed the other specs share leaves most tables empty. This fills them, so
// the lines around real rows are measured too. Its own project, because the
// parity flows assert on what those tables hold.
test("fill every table a page can draw", async ({ page }) => {
  test.setTimeout(90_000)
  await expectOk(
    await page.request.patch(`${API_ROOT}/settings`, {
      headers: authHeaders,
      data: { public_catalog: true },
    }),
    "publish the model catalog",
  )
  const workspace =
    (await create(page, "/workspaces", {
      name: LINES.workspace,
      description: "A second workspace, so its lanes have something in them",
    })) ??
    (
      await rows<Record<string, string>>(page, "/workspaces?skip=0&limit=1000")
    ).find((row) => row.name === LINES.workspace)
  const organization = await page.request.get(`${API_ROOT}/organizations/me`, {
    headers: authHeaders,
  })
  await expectOk(organization, "read the organization")
  const { organization: mine } = (await organization.json()) as {
    organization: { id: string }
  }

  for (const name of ["lines-reader", "lines-writer", "lines-ci"])
    await create(page, "/keys", {
      key_name: name,
      user_id: `${name}@example.com`,
    })

  for (const name of ["Lines key", "Lines second key"])
    await create(page, "/organizations/me/provider-keys", {
      provider: "openai",
      name,
      api_key: "sk-not-a-real-credential",
    })
  await create(page, "/hosted-providers", {
    provider: "openai",
    name: LINES.hostedProvider,
    api_key: "sk-not-a-real-credential",
    api_base: "http://127.0.0.1:9/v1",
  })
  for (const model of ["Qwen/Qwen3.5-9B", "deepseek-ai/DeepSeek-V3.2"])
    await create(page, `/hosted-providers/${LINES.hostedProvider}/models`, {
      model,
      input_price_per_million: 0.1,
      output_price_per_million: 0.4,
    })

  await create(page, "/routing/policies", {
    name: LINES.policy,
    spec: {
      select: [
        {
          router: "weighted",
          candidates: ["openai:gpt-4o", "anthropic:claude-3-5-haiku-latest"],
          weights: {
            "openai:gpt-4o": 70,
            "anthropic:claude-3-5-haiku-latest": 30,
          },
        },
        { default: "openai:gpt-4o" },
      ],
      on_failure: ["groq:llama-3.3-70b-versatile"],
    },
  })

  await create(page, "/budgets", {
    name: "Lines deployment budget",
    max_budget: 100,
    reset_alignment: "calendar_month",
  })
  const budget = await create(page, "/organizations/me/budgets", {
    name: "Lines monthly",
    max_budget: 250,
    reset_alignment: "calendar_month",
  })
  if (budget)
    await create(page, "/organizations/me/spend-ceilings", {
      scope_type: "organization",
      scope_id: mine.id,
      budget_id: budget.budget_id,
      name: "Whole organization",
    })

  await create(page, "/organizations/me/domains", {
    domain: "lines.example.com",
  })
  for (const email of ["lines-one@example.com", "lines-two@example.com"])
    await create(page, "/organizations/me/member-invitations", { email })

  const mcp = {
    url: "https://example.com/mcp",
    authorization_token: "not-a-real-token",
    allowed_tools: ["search_issues", "get_file"],
    read_tools: ["get_file"],
  }
  await create(page, "/organizations/me/mcp-servers", {
    ...mcp,
    name: "lines-shared",
  })
  if (workspace)
    await create(page, `/workspaces/${workspace.id}/mcp-servers`, {
      ...mcp,
      name: "lines-own",
    })
  const [main] = (
    await rows<Record<string, string>>(page, "/workspaces?skip=0&limit=1000")
  ).filter((row) => row.name !== LINES.workspace)
  if (main)
    await create(page, `/workspaces/${main.id}/mcp-servers`, {
      ...mcp,
      name: "lines-own",
    })

  for (const kind of ["search", "fetch"])
    await create(page, "/organizations/me/web-search-keys", {
      kind,
      provider: "exa",
      name: `Lines ${kind}`,
      api_key: "exa-not-a-real-credential",
    })
})
