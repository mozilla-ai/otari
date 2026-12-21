import { screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"

import { mockApi, renderPage } from "@/tests/activity"
import { FailureBlock } from "./FailureBlock"
import { classifyFailure, type FailureFacts } from "./failure"

const recovered: FailureFacts = {
  statusCode: 400,
  errorCode: null,
  errorReason: null,
  provider: "bedrock",
  model: "claude-sonnet-5-5",
  isCancelled: false,
  answer: { provider: "fireworks", cost: 0.009 },
  cost: 0,
}

function renderBlock(facts: FailureFacts, message: string) {
  return renderPage(
    <FailureBlock
      failure={classifyFailure(facts, !!message)}
      facts={facts}
      message={message}
    />,
    "/traces",
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("FailureBlock", () => {
  it("states Otari's facts, then the catalog's explanation and its one next step", async () => {
    mockApi({})
    renderBlock(
      recovered,
      "ValidationException: 'reasoning_effort' is not supported for this model.",
    )

    expect(
      await screen.findByText("Rejected by Amazon Bedrock"),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Already recovered, no retry needed\./),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        "Amazon Bedrock doesn't accept the reasoning_effort parameter for claude-sonnet-5-5.",
      ),
    ).toBeInTheDocument()
    expect(screen.getByText("To avoid it next time:")).toBeInTheDocument()
    expect(
      screen.getByText("Remove reasoning_effort from your agent's request."),
    ).toBeInTheDocument()
    expect(screen.queryByText(/nothing to do/i)).toBeNull()
    expect(screen.queryByText(/Written by AI/)).toBeNull()
    expect(
      screen.getByRole("button", { name: "Message from Amazon Bedrock" }),
    ).toHaveAttribute("aria-expanded", "true")
  })

  it("shows the provider's own words and one generic step when no entry matches", async () => {
    mockApi({})
    const message = "ValidationException: The request could not be validated."
    renderBlock({ ...recovered, answer: undefined }, message)

    expect(await screen.findByText("Next step:")).toBeInTheDocument()
    expect(
      screen.getByText(
        "Fix what Amazon Bedrock's message names in your agent's request.",
      ),
    ).toBeInTheDocument()
    expect(screen.getByText(message)).toBeInTheDocument()
  })

  it("keeps an unexplained 402 neutral", async () => {
    mockApi({})
    renderBlock(
      {
        statusCode: 402,
        errorCode: null,
        errorReason: null,
        provider: "openrouter",
        isCancelled: false,
      },
      "This request requires more credits, or fewer max_tokens.",
    )

    expect(await screen.findByText("Payment required")).toBeInTheDocument()
    expect(
      screen.getByText(/Check the payment requirement/),
    ).toBeInTheDocument()
  })

  it("gives a call that never reached a provider a next step, not an empty message", async () => {
    mockApi({})
    renderBlock(
      {
        statusCode: null,
        errorCode: null,
        errorReason: null,
        provider: null,
        model: "unknown-model",
        isCancelled: false,
      },
      "",
    )

    expect(
      await screen.findByText("Not sent to a provider"),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        "Check that unknown-model is listed in Models for this workspace, then send the request again.",
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText("No message recorded.")).toBeNull()
  })

  it("offers no provider message when the client cut a call short", async () => {
    mockApi({})
    renderBlock(
      {
        statusCode: 200,
        errorCode: null,
        errorReason: null,
        provider: "fireworks",
        isCancelled: true,
        cost: 0.0042,
      },
      "",
    )

    expect(await screen.findByText("Disconnected")).toBeInTheDocument()
    expect(
      screen.queryByRole("button", { name: /^Message from/ }),
    ).not.toBeInTheDocument()
  })
})
