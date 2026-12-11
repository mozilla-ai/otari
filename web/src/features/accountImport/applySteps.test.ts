import { describe, expect, it } from "vitest"
import { importResult } from "@/tests/accountImport"
import {
  applySteps,
  resultSummary,
  stepLine,
  stepsRepeatSummary,
} from "./applySteps"
import { maskedTail } from "./planFormat"

describe("applySteps", () => {
  it("lists what the apply will do, the fallback last", () => {
    expect(
      applySteps({ keys: 1, budgets: 1, providerKeys: 1 }, "sk-or-v1-a1…a1b2"),
    ).toEqual([
      { kind: "key", count: 1 },
      { kind: "budget", count: 1 },
      { kind: "provider_key", count: 1 },
      { kind: "fallback", label: "sk-or-v1-a1…a1b2" },
    ])
    expect(
      applySteps({ keys: 2, budgets: 0, providerKeys: 0 }, undefined),
    ).toEqual([{ kind: "key", count: 2 }])
  })

  it("runs in the present tense and finishes in the past", () => {
    const step = { kind: "key", count: 2 } as const
    expect(stepLine(step, undefined)).toEqual({
      state: "running",
      text: "Creating 2 keys",
    })
    expect(stepLine(step, importResult())).toEqual({
      state: "done",
      text: "Created 2 keys",
    })
  })

  it("never ticks a provider key that failed", () => {
    const result = importResult({
      results: [
        {
          item_id: "provider_key:openai",
          kind: "provider_key",
          outcome: "failed",
          message: "OpenAI refused the key.",
        },
      ],
    })
    expect(stepLine({ kind: "provider_key", count: 1 }, result)).toEqual({
      state: "failed",
      text: "1 provider key failed",
    })
    expect(
      stepLine(
        { kind: "fallback", label: "sk-or-v1-a1…a1b2" },
        {
          ...result,
          fallback: { outcome: "failed", message: "no credits" },
        },
      ),
    ).toEqual({
      state: "failed",
      text: "OpenRouter wasn't connected for requests",
    })
  })

  it("names what failed, and leaves out provider keys nobody pasted", () => {
    const result = importResult({
      results: [
        {
          item_id: "provider_key:openai",
          kind: "provider_key",
          outcome: "failed",
          message: "OpenAI refused the key.",
        },
        {
          item_id: "provider_key:anthropic",
          kind: "provider_key",
          outcome: "already_imported",
        },
        {
          item_id: "provider_key:mistral",
          kind: "provider_key",
          outcome: "skipped",
        },
      ],
    })
    expect(stepLine({ kind: "provider_key", count: 2 }, result)).toEqual({
      state: "failed",
      text: "Provider keys: 1 already in Otari, 1 failed",
    })
  })

  it("says a provider key a retried apply found stored already", () => {
    const result = importResult({
      results: [
        {
          item_id: "provider_key:openai",
          kind: "provider_key",
          outcome: "already_imported",
        },
        {
          item_id: "provider_key:anthropic",
          kind: "provider_key",
          outcome: "created",
        },
      ],
    })
    expect(stepLine({ kind: "provider_key", count: 2 }, result)).toEqual({
      state: "done",
      text: "Stored 1 provider key, 1 already in Otari",
    })
    expect(
      stepLine(
        { kind: "provider_key", count: 1 },
        {
          ...result,
          results: [result.results[0] as (typeof result.results)[number]],
        },
      ),
    ).toEqual({ state: "done", text: "1 provider key already in Otari" })
  })

  it("names the OpenRouter route without calling it a fallback", () => {
    const step = { kind: "fallback", label: "sk-or-v1-a1…a1b2" } as const
    const key = maskedTail("sk-or-v1-a1…a1b2")
    expect(stepLine(step, undefined).text).toBe(
      `Connecting OpenRouter for requests (${key})`,
    )
    expect(stepLine(step, importResult()).text).toBe(
      `Requests can go through OpenRouter (${key})`,
    )
  })

  it("sums up keys, spend limits, provider keys and the OpenRouter route", () => {
    expect(
      resultSummary(
        importResult({
          results: [
            {
              item_id: "budget:prod-backend",
              kind: "budget",
              outcome: "created",
            },
          ],
        }),
      ),
    ).toBe(
      `Created 1 key, set 1 spend limit and connected OpenRouter for requests (${maskedTail("sk-or-v1-a1…a1b2")}).`,
    )
    expect(
      resultSummary(
        importResult({
          created_keys: [],
          fallback: { outcome: "not_requested" },
        }),
      ),
    ).toBe("Nothing new was created.")
  })

  it("adds what failed to the summary, by kind", () => {
    expect(
      resultSummary(
        importResult({
          fallback: { outcome: "failed", message: "no" },
          results: [
            {
              item_id: "provider_key:openai",
              kind: "provider_key",
              outcome: "failed",
            },
          ],
        }),
      ),
    ).toBe(
      "Created 1 key. 1 provider key failed, OpenRouter wasn't connected for requests.",
    )
  })
})

describe("stepsRepeatSummary", () => {
  const fallback = { kind: "fallback", label: "sk-or-v1-a1…a1b2" } as const

  it("drops a lone route step the summary already names", () => {
    const result = importResult({ created_keys: [] })
    expect(resultSummary(result)).toBe(
      "Connected OpenRouter for requests (••••a1b2).",
    )
    expect(stepsRepeatSummary([fallback], result)).toBe(true)
  })

  it("keeps a lone step that says what the summary leaves out", () => {
    const already = importResult({
      created_keys: [],
      fallback: { ...importResult().fallback, outcome: "already_configured" },
    })
    expect(stepsRepeatSummary([fallback], already)).toBe(false)
    const limits = importResult({
      created_keys: [],
      results: [
        {
          item_id: "budget:prod-backend",
          kind: "budget",
          outcome: "already_imported",
          message: null,
        },
      ],
    })
    expect(stepsRepeatSummary([{ kind: "budget", count: 1 }], limits)).toBe(
      false,
    )
  })

  it("drops a lone provider-key step beside a key nobody pasted", () => {
    const result = importResult({
      created_keys: [],
      fallback: { ...importResult().fallback, outcome: "not_requested" },
      results: [
        {
          item_id: "provider_key:openai",
          kind: "provider_key",
          outcome: "failed",
          message: null,
        },
        {
          item_id: "provider_key:anthropic",
          kind: "provider_key",
          outcome: "skipped",
          message: null,
        },
      ],
    })
    expect(resultSummary(result)).toBe(
      "Nothing new was created. 1 provider key failed.",
    )
    expect(
      stepsRepeatSummary([{ kind: "provider_key", count: 1 }], result),
    ).toBe(true)
  })

  it("keeps several steps, which the summary only adds up", () => {
    expect(
      stepsRepeatSummary(
        [{ kind: "budget", count: 1 }, fallback],
        importResult({ created_keys: [] }),
      ),
    ).toBe(false)
  })
})
