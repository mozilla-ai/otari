import { describe, expect, it } from "vitest"
import { ApiError } from "@/shared/api/client"
import { describeImportError, needsRescan } from "./importErrors"

describe("describeImportError", () => {
  it.each([
    [
      new ApiError(400, "x", "import_source_key_rejected"),
      "key_rejected",
      "OpenRouter didn't recognize this key.",
    ],
    [
      new ApiError(429, "x", "import_source_rate_limited"),
      "rate_limited",
      "OpenRouter is busy and asked us to slow down.",
    ],
    [
      new ApiError(502, "Internal server error"),
      "unreachable",
      "Couldn't reach OpenRouter.",
    ],
    [
      new ApiError(404, "x", "import_plan_not_found"),
      "plan_expired",
      "This review is out of date.",
    ],
    [
      new ApiError(409, "x", "import_already_applied"),
      "already_applied",
      "This import was already applied.",
    ],
    [
      new ApiError(403, "Forbidden"),
      "forbidden",
      "Only an owner or admin of this Otari organization can import.",
    ],
  ])("reads %o as %s", (error, kind, title) => {
    expect(describeImportError(error)).toMatchObject({ kind, title })
  })

  it("says an unanswered apply may have finished", () => {
    for (const error of [
      new ApiError(504, "Gateway Timeout"),
      new TypeError("Failed to fetch"),
    ]) {
      const copy = describeImportError(error, "apply")
      expect(copy.kind).toBe("apply_unconfirmed")
      expect(copy.title).toBe("The import may have finished.")
      expect(copy.detail).not.toMatch(/Nothing was/)
    }
  })

  it("says an apply the gateway failed created no key, and may be retried", () => {
    for (const status of [500, 502, 503]) {
      const copy = describeImportError(new ApiError(status, "x"), "apply")
      expect(copy.kind).toBe("apply_failed")
      expect(copy.detail).toMatch(/No Otari key or budget was created/)
    }
    // Reading writes nothing, so there it is an unreachable OpenRouter.
    expect(describeImportError(new ApiError(502, "x")).kind).toBe("unreachable")
  })

  it("keeps the gateway's own words for a refused selection, never a 5xx body", () => {
    expect(
      describeImportError(
        new ApiError(
          400,
          "Budget budget:a needs its key.",
          "import_selection_invalid",
        ),
      ).detail,
    ).toBe("Budget budget:a needs its key.")
    expect(
      describeImportError(new ApiError(502, "upstream trace")).detail,
    ).not.toContain("upstream")
  })

  it("gives every refusal a sentence on what to do next", () => {
    for (const error of [
      new ApiError(429, "x", "import_source_rate_limited"),
      new ApiError(429, "x"),
      new ApiError(404, "x", "import_plan_not_found"),
    ]) {
      expect(describeImportError(error).detail).not.toBe("")
    }
  })

  it("sends a review that can only fail again back to a scan", () => {
    expect(needsRescan(new ApiError(404, "x", "import_plan_not_found"))).toBe(
      true,
    )
    expect(needsRescan(new ApiError(409, "x", "import_already_applied"))).toBe(
      true,
    )
    expect(needsRescan(new ApiError(504, "x"))).toBe(true)
    expect(
      needsRescan(new ApiError(400, "x", "import_selection_invalid")),
    ).toBe(false)
    expect(needsRescan(undefined)).toBe(false)
  })
})
