import { createMemoryHistory, createRouter } from "@tanstack/react-router"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { routeTree } from "@/routeTree.gen"
import { parseSearch, stringifySearch } from "@/shared/helpers/search"
import {
  readRememberedRange,
  rememberRange,
  searchWithRememberedRange,
} from "./rememberedRange"

beforeEach(() => {
  localStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe("remembered range", () => {
  it("reads back what was remembered, per view", () => {
    rememberRange("requests", "7d")
    rememberRange("sessions", "1h")

    expect(readRememberedRange("requests")).toBe("7d")
    expect(readRememberedRange("sessions")).toBe("1h")
  })

  it("remembers nothing until a preset is picked", () => {
    expect(readRememberedRange("requests")).toBeUndefined()
    expect(readRememberedRange("sessions")).toBeUndefined()
  })

  it("leaves another view's memory alone", () => {
    rememberRange("requests", "7d")

    expect(readRememberedRange("sessions")).toBeUndefined()
  })

  it("ignores a stored value that is not one of the view's presets", () => {
    localStorage.setItem("otari.observe.range.requests", "12mo")
    localStorage.setItem("otari.observe.range.sessions", "custom")

    expect(readRememberedRange("requests")).toBeUndefined()
    expect(readRememberedRange("sessions")).toBeUndefined()

    localStorage.setItem("otari.observe.range.requests", "")
    expect(readRememberedRange("requests")).toBeUndefined()
  })

  it("falls back when storage throws on read or write", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError")
    })
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError")
    })

    expect(() => rememberRange("requests", "7d")).not.toThrow()
    expect(readRememberedRange("requests")).toBeUndefined()
    expect(searchWithRememberedRange("requests", {})).toBeUndefined()
  })
})

describe("searchWithRememberedRange", () => {
  it("adds the remembered preset to a search that names no window", () => {
    rememberRange("requests", "7d")

    expect(
      searchWithRememberedRange("requests", { model: "gpt-4o", page: "2" }),
    ).toEqual({ model: "gpt-4o", page: "2", range: "7d" })
  })

  it("opens on the default when nothing is remembered", () => {
    expect(searchWithRememberedRange("requests", {})).toBeUndefined()
  })

  it("leaves the default alone when that is what was remembered", () => {
    rememberRange("requests", "24h")

    expect(searchWithRememberedRange("requests", {})).toBeUndefined()
  })

  it("lets a range, a start or an end in the URL win", () => {
    rememberRange("requests", "7d")

    for (const search of [
      { range: "30d" },
      { range: "24h" },
      { range: "" },
      { start_date: "2026-10-01T00:00:00.000Z" },
      { end_date: "2026-10-02T00:00:00.000Z" },
    ]) {
      expect(searchWithRememberedRange("requests", search)).toBeUndefined()
    }
  })

  it("applies each view's own memory", () => {
    rememberRange("requests", "7d")
    rememberRange("sessions", "all")

    expect(searchWithRememberedRange("requests", {})).toEqual({ range: "7d" })
    expect(searchWithRememberedRange("sessions", {})).toEqual({ range: "all" })
  })
})

// The real route tree, once its redirects have run.
async function open(url: string) {
  const history = createMemoryHistory({ initialEntries: [url] })
  const router = createRouter({
    routeTree,
    history,
    parseSearch,
    stringifySearch,
  })
  await router.load()
  return {
    path: router.state.location.pathname,
    search: router.state.location.search,
    // A replace leaves the one entry the router started with.
    entries: history.length,
  }
}

describe("opening Requests and Sessions", () => {
  it("lands on the remembered preset before the page mounts, in place", async () => {
    rememberRange("requests", "7d")
    rememberRange("sessions", "1h")

    const requests = await open("/requests?model=gpt-4o")
    expect(requests.path).toBe("/requests")
    expect(requests.search).toEqual({ model: "gpt-4o", range: "7d" })
    expect(requests.entries).toBe(1)

    const sessions = await open("/traces")
    expect(sessions.path).toBe("/traces")
    expect(sessions.search).toEqual({ range: "1h" })
    expect(sessions.entries).toBe(1)
  })

  it("keeps a link's own window", async () => {
    rememberRange("requests", "7d")

    expect((await open("/requests?range=30d")).search).toEqual({
      range: "30d",
    })
    expect(
      (await open("/requests?start_date=2026-10-01T00:00:00.000Z")).search,
    ).toEqual({ start_date: "2026-10-01T00:00:00.000Z" })
  })

  it("follows the old Activity path onto the remembered preset", async () => {
    rememberRange("requests", "7d")

    const landed = await open("/activity")
    expect(landed.path).toBe("/requests")
    expect(landed.search).toEqual({ range: "7d" })
  })

  it("opens on the default with nothing remembered", async () => {
    expect((await open("/requests")).search).toEqual({})
    expect((await open("/traces")).search).toEqual({})
  })

  it("opens on the default when storage is blocked", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError")
    })

    expect((await open("/requests")).search).toEqual({})
  })
})
