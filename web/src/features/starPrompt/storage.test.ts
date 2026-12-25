// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  readStoredStarPrompt,
  STAR_PROMPT_RETIRED_KEY,
  writeRetirement,
} from "@/features/starPrompt/storage"

afterEach(() => {
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe("storage", () => {
  it("reads the retirement it wrote", () => {
    writeRetirement("starred")
    expect(readStoredStarPrompt()).toEqual({ retired: "starred" })
    expect(window.localStorage.getItem(STAR_PROMPT_RETIRED_KEY)).toBe("starred")
  })

  it("treats a malformed value as not retired", () => {
    window.localStorage.setItem(STAR_PROMPT_RETIRED_KEY, "maybe")
    expect(readStoredStarPrompt()).toEqual({ retired: null })
  })

  it("refuses the state when the read throws", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("storage is off")
    })
    expect(readStoredStarPrompt()).toBeNull()
  })

  it("keeps going when the write is refused", () => {
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("storage is full")
    })
    expect(() => writeRetirement("dismissed")).not.toThrow()
  })
})
