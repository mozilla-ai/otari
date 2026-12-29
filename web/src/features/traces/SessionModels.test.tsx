import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it } from "vitest"

import type { SessionModel } from "@/client"
import {
  modelsReadout,
  SessionModels,
  sessionMakers,
} from "@/features/traces/SessionModels"

const FLASH: SessionModel = {
  model: "accounts/fireworks/models/deepseek-v4p1-flash-1017",
  name: "DeepSeek V4.1 Flash 1017",
  maker: "deepseek",
}
const OPUS: SessionModel = {
  model: "claude-opus-5",
  name: "Claude Opus 5",
  maker: "anthropic",
}
const SONNET: SessionModel = {
  model: "anthropic/claude-sonnet-5",
  name: "claude-sonnet-5",
  maker: "anthropic",
}
const KIMI: SessionModel = {
  model: "kimi-k2.6",
  name: "Kimi K2.6",
  maker: "moonshotai",
}
const GEMINI: SessionModel = {
  model: "gemini-3.5-flash",
  name: "Gemini 3.5 Flash",
  maker: "google",
}
const INKLING: SessionModel = {
  model: "thinkingmachines/inkling",
  name: "Inkling",
  maker: "thinkingmachines",
}
const TUNED: SessionModel = {
  model: "accounts/acme/models/tuned",
  name: "accounts/acme/models/tuned",
  maker: null,
}

const makers = (models: SessionModel[]) =>
  sessionMakers(models).map((one) => one.maker)

describe("sessionMakers", () => {
  it("gives one mark per maker, in the order of their models", () => {
    expect(makers([OPUS, KIMI, SONNET, FLASH])).toEqual([
      "anthropic",
      "moonshotai",
      "deepseek",
    ])
  })

  it("stops at three makers", () => {
    expect(makers([FLASH, GEMINI, KIMI, OPUS, INKLING])).toEqual([
      "deepseek",
      "google",
      "moonshotai",
    ])
  })

  it("gives each model nobody can say who made a mark of its own, named for the model", () => {
    expect(sessionMakers([TUNED, FLASH])).toEqual([
      {
        key: "model:accounts/acme/models/tuned",
        label: "accounts/acme/models/tuned",
        maker: null,
      },
      { key: "deepseek", label: "deepseek", maker: "deepseek" },
    ])
  })
})

describe("modelsReadout", () => {
  it("names one model alone", () => {
    expect(modelsReadout([FLASH])).toBe("DeepSeek V4.1 Flash 1017")
  })

  it("names the main model, then counts and names the others", () => {
    expect(modelsReadout([OPUS, SONNET])).toBe(
      "Claude Opus 5, and 1 other model: claude-sonnet-5",
    )
    expect(modelsReadout([FLASH, GEMINI, KIMI])).toBe(
      "DeepSeek V4.1 Flash 1017, and 2 other models: Gemini 3.5 Flash, Kimi K2.6",
    )
  })
})

describe("SessionModels", () => {
  it("shows a single model without a count or tooltip trigger", async () => {
    render(<SessionModels models={[FLASH]} />)

    expect(screen.getAllByText("DeepSeek V4.1 Flash 1017")).toHaveLength(2)
    expect(screen.queryByText(/^\+/)).toBeNull()
    await userEvent.tab()
    expect(document.body).toHaveFocus()
    expect(screen.queryByRole("tooltip")).toBeNull()
  })

  it("counts every other model, makers shared or not, and lists them all on focus", async () => {
    render(<SessionModels models={[FLASH, GEMINI, KIMI, OPUS, SONNET]} />)

    expect(screen.getByText("+4")).toBeInTheDocument()
    expect(
      screen.getByText(
        "DeepSeek V4.1 Flash 1017, and 4 other models: Gemini 3.5 Flash, Kimi K2.6, Claude Opus 5, claude-sonnet-5",
      ),
    ).toBeInTheDocument()

    // Hover never fires under jsdom; keyboard focus opens the same tooltip.
    await userEvent.tab()
    const list = within(await screen.findByRole("tooltip")).getAllByRole(
      "listitem",
    )
    expect(list.map((item) => item.textContent)).toEqual([
      "DeepSeek V4.1 Flash 1017",
      "Gemini 3.5 Flash",
      "Kimi K2.6",
      "Claude Opus 5",
      "claude-sonnet-5",
    ])
  })

  it("shows a model the catalog does not list by the name it was given", () => {
    render(<SessionModels models={[SONNET]} />)

    expect(screen.getAllByText("claude-sonnet-5")).toHaveLength(2)
  })

  it("draws a maker with no mark as its initial", () => {
    render(<SessionModels models={[INKLING]} />)

    expect(screen.getByText("t")).toBeInTheDocument()
  })

  it("shows the table's dash for a session that recorded no model", () => {
    render(<SessionModels models={[]} />)

    expect(screen.getByText("—")).toBeInTheDocument()
  })
})
