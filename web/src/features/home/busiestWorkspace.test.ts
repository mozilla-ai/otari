import { describe, expect, it } from "vitest"
import { busiestWorkspace } from "@/features/home/busiestWorkspace"

const use = (cost: number, requests = 1) => ({ cost, requests })

describe("busiestWorkspace", () => {
  it("picks the workspace that spent the most, the first on a tie", () => {
    expect(busiestWorkspace(["a", "b", "c"], [use(1, 9), use(3), use(3)])).toBe(
      "b",
    )
  })

  it("settles equal costs by requests, as when every model was free", () => {
    expect(busiestWorkspace(["a", "b"], [use(0, 0), use(0, 4)])).toBe("b")
  })

  it("leaves a failed read out rather than reading it as nothing spent", () => {
    expect(busiestWorkspace(["a", "b"], [undefined, use(0)])).toBe("b")
  })

  it("has no answer when every read failed, so the selection stays put", () => {
    expect(busiestWorkspace(["a", "b"], [undefined, undefined])).toBeUndefined()
  })
})
