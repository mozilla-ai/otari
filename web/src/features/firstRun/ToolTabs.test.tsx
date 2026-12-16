import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"
import type { ModelObject } from "@/client"
import { CodingToolSetup } from "./ToolTabs"

const model: ModelObject = {
  id: "deepseek/deepseek-v4.1-flash-1214",
  name: "DeepSeek Flash",
  object: "model",
  created: 0,
  owned_by: "vendor",
  deployment_managed: true,
  pricing_source: "deployment",
  pricing: {
    unit: "token",
    input_price_per_million: 0.098,
    output_price_per_million: 0.294,
    cache_read_price_per_million: 0.00294,
    cache_write_price_per_million: 0,
    pricing_tiers: [
      { min_input_tokens: 200_000, input_price_per_million: 0.175 },
    ],
  },
  context_window: 1_048_576,
  max_output_tokens: 384_000,
  supported_parameters: ["reasoning", "tools"],
  reasoning: { supported_efforts: ["low", "high", "invalid-effort"] },
  architecture: {
    input_modalities: ["text", "image"],
    output_modalities: ["text"],
  },
}

const setup = (
  catalog: ModelObject[],
  catalogStatus: "pending" | "error" | "success" = "success",
  retryCatalog = vi.fn(),
) => (
  <CodingToolSetup
    arrangement="panel"
    baseUrl="https://gateway.example"
    catalog={catalog}
    catalogStatus={catalogStatus}
    retryCatalog={retryCatalog}
    tab="opencode"
    shownKey="hidden"
    copyKey="secret-key"
    onTabChange={vi.fn()}
  />
)
const summary = { name: "OpenCode model summary" }

it("summarizes the launch model using the same filtered metadata as the config", () => {
  const { rerender } = render(
    setup([{ ...model, id: "private", private_only: true }, model]),
  )
  const details = screen.getByRole("region", summary)
  const config = screen.getByRole("region", { name: "OpenCode step 1 code" })
  expect(
    screen.getByRole("region", { name: "OpenCode step 2 code" }),
  ).toHaveTextContent("otari/deepseek/deepseek-v4.1-flash-1214")
  expect(config).not.toHaveTextContent("DeepSeek Flash")
  expect(details).not.toHaveTextContent(/private|secret-key|invalid-effort/)
  for (const value of [
    "DeepSeek Flash",
    model.id,
    "https://gateway.example/api/v1",
    "1,048,576",
    "384,000",
    "$0.098",
    "$0.294",
    "$0.00294",
    "200,000 input tokens or more",
    "$0.175",
    "image",
    "high",
  ])
    expect(details).toHaveTextContent(value)
  expect(details).toHaveTextContent(/\$0(?![.\d])/)

  rerender(
    setup([
      {
        ...model,
        id: "second-coder",
        name: "Second",
        pricing_source: "none",
        max_output_tokens: undefined,
      },
    ]),
  )
  expect(details).toHaveTextContent("Second")
  expect(details).toHaveTextContent("Not listed")
  expect(details).not.toHaveTextContent(/DeepSeek|\$|1,048,576/)
  expect(config).toHaveTextContent('"second-coder"')
  rerender(setup([{ ...model, id: "other/chat" }]))
  expect(screen.queryByRole("region", summary)).toBeNull()
  expect(screen.getByText(/No coding models are available/)).toBeInTheDocument()
})

it("distinguishes loading and errors before offering an explicit chat choice", async () => {
  const user = userEvent.setup()
  const retry = vi.fn()
  const { rerender } = render(setup([], "pending"))
  expect(screen.getByText("Loading workspace models…")).toBeVisible()
  expect(screen.queryByText(/No coding models/)).toBeNull()
  rerender(setup([], "error", retry))
  await user.click(screen.getByRole("button", { name: "Try again" }))
  expect(retry).toHaveBeenCalledOnce()
  const chat = { ...model, id: "local/chat", name: "Local" }
  rerender(setup([chat, { ...model, private_only: true }]))
  expect(screen.queryByRole("region", summary)).toBeNull()
  await user.click(
    screen.getByRole("button", { name: /Chat model for this setup/ }),
  )
  await user.click(await screen.findByRole("option", { name: "local/chat" }))
  expect(screen.getByRole("region", summary)).toHaveTextContent("local/chat")
  expect(
    screen.getByRole("region", { name: "OpenCode step 1 code" }),
  ).not.toHaveTextContent(model.id)
  rerender(setup([]))
  expect(screen.queryByRole("region", summary)).toBeNull()
})
